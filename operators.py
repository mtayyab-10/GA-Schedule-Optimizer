import random
import copy
from chromosome import (
    get_course_slots, slots_overlap, student_has_time_conflict,
    exceeds_daily_limit, blocked_time_violated
)
from utils import (
    get_valid_sections, repair_student_schedule, pick_section
)

# ---------------------------------------------------------
# Repair Helper
# ---------------------------------------------------------

def _repair_if_needed(chrom, catalog, students, max_attempts=10):
    """Automatically fixes schedules that violate hard rules after a swap."""
    for sid, sdata in chrom.items():
        req = students['students'][sid]
        courses = sdata['courses']

        # Check for any of the 3 main "Hard" dealbreakers
        conflict = student_has_time_conflict(courses)
        over_limit = exceeds_daily_limit(courses, req.get('max_courses_per_day', 3))
        blocked = blocked_time_violated(courses, req['time_preferences']['blocked']['slots'])
        
        if conflict or over_limit or blocked:
            chrom[sid]['courses'] = repair_student_schedule(
                sid, courses, catalog, students, max_attempts
            )
    return chrom


# ---------------------------------------------------------
# Crossover Operators (DNA Mixing)
# ---------------------------------------------------------

def single_point_crossover(p1, p2, catalog, students):
    """Cuts the student list at one point and swaps the halves."""
    student_ids = list(p1.keys())
    cut = random.randint(1, len(student_ids) - 1)

    child1, child2 = {}, {}
    for i, sid in enumerate(student_ids):
        if i < cut:
            child1[sid] = copy.deepcopy(p1[sid])
            child2[sid] = copy.deepcopy(p2[sid])
        else:
            child1[sid] = copy.deepcopy(p2[sid])
            child2[sid] = copy.deepcopy(p1[sid])

    return _repair_if_needed(child1, catalog, students), _repair_if_needed(child2, catalog, students)


def uniform_crossover(p1, p2, catalog, students):
    """For every student, flips a coin to decide which parent to follow."""
    child1, child2 = {}, {}
    for sid in p1:
        if random.random() < 0.5:
            child1[sid] = copy.deepcopy(p1[sid])
            child2[sid] = copy.deepcopy(p2[sid])
        else:
            child1[sid] = copy.deepcopy(p2[sid])
            child2[sid] = copy.deepcopy(p1[sid])

    return _repair_if_needed(child1, catalog, students), _repair_if_needed(child2, catalog, students)


def course_based_crossover(p1, p2, catalog, students):
    """Swaps specific course sections between parents for the same student."""
    child1 = copy.deepcopy(p1)
    child2 = copy.deepcopy(p2)

    for sid in p1:
        courses1 = child1[sid]['courses']
        courses2 = child2[sid]['courses']

        # Map by ID to ensure we swap the same class
        map1 = {c['course_id']: c for c in courses1}
        map2 = {c['course_id']: c for c in courses2}

        for cid in list(map1.keys()):
            if cid in map2 and random.random() < 0.5:
                # Swap the section IDs
                map1[cid]['section'], map2[cid]['section'] = map2[cid]['section'], map1[cid]['section']
                # Update the schedules to match the new sections
                map1[cid]['schedule'] = get_course_slots(catalog, cid, map1[cid]['section'])
                map2[cid]['schedule'] = get_course_slots(catalog, cid, map2[cid]['section'])

        child1[sid]['courses'] = list(map1.values())
        child2[sid]['courses'] = list(map2.values())

    return _repair_if_needed(child1, catalog, students), _repair_if_needed(child2, catalog, students)


def crossover(p1, p2, catalog, students, probability=0.80, weights=(0.35, 0.35, 0.30)):
    """The master function that decides which crossover method to use."""
    if random.random() > probability:
        return copy.deepcopy(p1), copy.deepcopy(p2)

    r = random.random()
    if r < weights[0]:
        return single_point_crossover(p1, p2, catalog, students)
    elif r < (weights[0] + weights[1]):
        return uniform_crossover(p1, p2, catalog, students)
    else:
        return course_based_crossover(p1, p2, catalog, students)


# ---------------------------------------------------------
# Mutation Operators (Random Changes)
# ---------------------------------------------------------

def _section_change_mutation(chrom, catalog, students):
    """Picks one course and moves it to a different section/time."""
    sid = random.choice(list(chrom.keys()))
    courses = chrom[sid]['courses']
    if not courses: return chrom

    idx = random.randrange(len(courses))
    cid = courses[idx]['course_id']
    current_sec = courses[idx]['section']

    others = [c for i, c in enumerate(courses) if i != idx]
    valid = get_valid_sections(cid, catalog, sid, students, others)
    alternatives = [s for s in valid if s != current_sec]

    if alternatives:
        new_sec = random.choice(alternatives)
        chrom[sid]['courses'][idx] = {
            'course_id': cid,
            'section': new_sec,
            'schedule': get_course_slots(catalog, cid, new_sec)
        }
    return chrom


def _course_swap_mutation(chrom, catalog, students):
    """Tries to swap the time slots of two different courses for one student."""
    sid = random.choice(list(chrom.keys()))
    courses = chrom[sid]['courses']
    if len(courses) < 2: return chrom

    i, j = random.sample(range(len(courses)), 2)
    cid_i, cid_j = courses[i]['course_id'], courses[j]['course_id']
    sec_i, sec_j = courses[i]['section'], courses[j]['section']

    # Validate if they can actually swap
    valid_i = get_valid_sections(cid_i, catalog, sid, students, [c for k, c in enumerate(courses) if k != i])
    valid_j = get_valid_sections(cid_j, catalog, sid, students, [c for k, c in enumerate(courses) if k != j])
    
    if sec_j in valid_i:
        chrom[sid]['courses'][i] = {'course_id': cid_i, 'section': sec_j, 'schedule': get_course_slots(catalog, cid_i, sec_j)}
    if sec_i in valid_j:
        chrom[sid]['courses'][j] = {'course_id': cid_j, 'section': sec_i, 'schedule': get_course_slots(catalog, cid_j, sec_i)}

    if student_has_time_conflict(chrom[sid]['courses']):
        chrom[sid]['courses'] = repair_student_schedule(sid, chrom[sid]['courses'], catalog, students)
    return chrom


def _friend_alignment_mutation(chrom, catalog, students):
    """Forces friends into the same sections to maximize the social score."""
    candidate = copy.deepcopy(chrom)
    friend_pairs = [('S1','S3'),('S2','S4'),('S3','S5')]

    for s1, s2 in friend_pairs:
        if s1 not in candidate or s2 not in candidate: continue

        map1 = {c['course_id']: i for i, c in enumerate(candidate[s1]['courses'])}
        map2 = {c['course_id']: i for i, c in enumerate(candidate[s2]['courses'])}
        shared = set(map1) & set(map2)

        for cid in shared:
            idx1, idx2 = map1[cid], map2[cid]
            sec1, sec2 = candidate[s1]['courses'][idx1]['section'], candidate[s2]['courses'][idx2]['section']

            if sec1 == sec2: continue 

            # Attempt to move one friend to the other's section
            v1 = get_valid_sections(cid, catalog, s1, students, [c for i, c in enumerate(candidate[s1]['courses']) if i != idx1])
            v2 = get_valid_sections(cid, catalog, s2, students, [c for i, c in enumerate(candidate[s2]['courses']) if i != idx2])

            if sec1 in v2:
                candidate[s2]['courses'][idx2] = {'course_id': cid, 'section': sec1, 'schedule': get_course_slots(catalog, cid, sec1)}
            elif sec2 in v1:
                candidate[s1]['courses'][idx1] = {'course_id': cid, 'section': sec2, 'schedule': get_course_slots(catalog, cid, sec2)}
            else:
                # Find any section that works for both
                for sec in catalog['courses'][cid]['sections']:
                    s_id = sec['section_id']
                    if s_id in v1 and s_id in v2:
                        candidate[s1]['courses'][idx1] = {'course_id': cid, 'section': s_id, 'schedule': get_course_slots(catalog, cid, s_id)}
                        candidate[s2]['courses'][idx2] = {'course_id': cid, 'section': s_id, 'schedule': get_course_slots(catalog, cid, s_id)}
                        break

    return _repair_if_needed(candidate, catalog, students)


def _time_slot_shift_mutation(chrom, catalog, students):
    """Moves one course to a section that starts on a different day if possible."""
    sid = random.choice(list(chrom.keys()))
    courses = chrom[sid]['courses']
    if not courses:
        return chrom

    idx = random.randrange(len(courses))
    cid = courses[idx]['course_id']
    current_sec = courses[idx]['section']
    current_slots = courses[idx]['schedule']

    # Find what days the current section uses
    current_days = {s['day'] for s in current_slots}

    others = [c for i, c in enumerate(courses) if i != idx]
    valid = get_valid_sections(cid, catalog, sid, students, others)

    # Prefer a section on different days (true time-slot shift)
    different_day_secs = []
    same_day_secs = []
    for sec_id in valid:
        if sec_id == current_sec:
            continue
        sec_days = {s['day'] for s in get_course_slots(catalog, cid, sec_id)}
        if sec_days != current_days:
            different_day_secs.append(sec_id)
        else:
            same_day_secs.append(sec_id)

    alternatives = different_day_secs if different_day_secs else same_day_secs
    if alternatives:
        new_sec = random.choice(alternatives)
        chrom[sid]['courses'][idx] = {
            'course_id': cid,
            'section': new_sec,
            'schedule': get_course_slots(catalog, cid, new_sec)
        }
    return chrom


def mutate(chrom, catalog, students, rates=None):
    """Master mutation function. Checks each mutation type independently."""
    if rates is None:
        rates = {'section_change': 0.12, 'course_swap': 0.10, 'time_shift': 0.08, 'friend_align': 0.15}

    chrom = copy.deepcopy(chrom)

    if random.random() < rates.get('section_change', 0.12):
        chrom = _section_change_mutation(chrom, catalog, students)

    if random.random() < rates.get('course_swap', 0.10):
        chrom = _course_swap_mutation(chrom, catalog, students)

    if random.random() < rates.get('time_shift', 0.08):
        chrom = _time_slot_shift_mutation(chrom, catalog, students)

    if random.random() < rates.get('friend_align', 0.15):
        chrom = _friend_alignment_mutation(chrom, catalog, students)

    return chrom