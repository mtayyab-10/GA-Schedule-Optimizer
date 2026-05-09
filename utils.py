import json
import yaml
import random
import copy
from typing import Optional
from chromosome import (
    get_course_slots, slots_overlap, student_has_time_conflict,
    exceeds_daily_limit, blocked_time_violated, prerequisites_satisfied,
    courses_per_day
)

def load_data(catalog_path: str, students_path: str, config_path: str):
    # Load config and data files into standard dictionaries
    with open(catalog_path) as f: catalog = json.load(f)
    with open(students_path) as f: students = json.load(f)
    with open(config_path) as f: config = yaml.safe_load(f)
    return catalog, students, config

def get_valid_sections(course_id: str, catalog: dict, student_id: str,
                       students: dict, current_courses: list):
    # Find sections for a course that fit cleanly into the student's current schedule
    req = students['students'][student_id]
    blocked_set = {(b['day'], b['time']) for b in req['time_preferences']['blocked']['slots']}
    valid = []
    
    for sec in catalog['courses'][course_id]['sections']:
        sched = sec['schedule']
        
        # Skip if this section hits blocked times or overlaps with enrolled courses
        if any((s['day'], s['time']) in blocked_set for s in sched):
            continue
        if any(slots_overlap(sched, ex['schedule']) for ex in current_courses):
            continue
            
        # Ensure we aren't exceeding the student's maximum classes per day
        test_schedule = current_courses + [{'course_id': course_id, 'section': sec['section_id'], 'schedule': sched}]
        if not exceeds_daily_limit(test_schedule, req.get('max_courses_per_day', 3)):
            valid.append(sec['section_id'])
            
    return valid

def pick_section(course_id: str, catalog: dict, student_id: str,
                 students: dict, current_courses: list,
                 preferred_section: Optional[int] = None):
    # Select a valid section, prioritizing the preferred one if possible
    valid = get_valid_sections(course_id, catalog, student_id, students, current_courses)
    if not valid:
        return None
    
    sid = preferred_section if (preferred_section and preferred_section in valid) else random.choice(valid)
    return {'course_id': course_id, 'section': sid, 'schedule': get_course_slots(catalog, course_id, sid)}

def pick_electives(student_id: str, students: dict, catalog: dict,
                   current_courses: list, n_needed: int, mode: str = 'random'):
    # Assign eligible electives based on completed prerequisites
    req = students['students'][student_id]
    pool = list(req['required_courses']['elective_pool'])
    completed = set(req['completed_courses'])
    co_enrolled = pool + [c['course_id'] for c in current_courses]
    
    available = [cid for cid in pool if prerequisites_satisfied(cid, catalog, completed, co_enrolled)]
    random.shuffle(available)
    
    chosen = []
    temp_cart = list(current_courses)
    
    for cid in available:
        if len(chosen) >= n_needed: break
        
        assignment = pick_section(cid, catalog, student_id, students, temp_cart)
        if assignment:
            chosen.append(assignment)
            temp_cart.append(assignment)
            
    return chosen

def compute_diversity(population: list):
    # Calculate the percentage of completely unique schedules across the population
    if not population: return 0.0
    unique_schedules = {chromosome_fingerprint(chrom) for chrom in population}
    return len(unique_schedules) / len(population)

def repair_student_schedule(student_id: str, courses: list, catalog: dict, 
                            students: dict, max_attempts: int = 10):
    # Attempt to resolve schedule conflicts without dropping necessary courses
    req = students['students'][student_id]
    blocked_set = {(b['day'], b['time']) for b in req['time_preferences']['blocked']['slots']}

    def _sec_blocked(sched):
        return any((s['day'], s['time']) in blocked_set for s in sched)

    def _conflict_indices(sched, placed):
        return [i for i, ex in enumerate(placed) if slots_overlap(sched, ex['schedule'])]

    def _all_sections(cid, preferred_first=None):
        options = [(sec['section_id'], get_course_slots(catalog, cid, sec['section_id'])) 
                   for sec in catalog['courses'][cid]['sections'] if not _sec_blocked(sec['schedule'])]
        if preferred_first:
            options.sort(key=lambda x: 0 if x[0] == preferred_first else 1)
        return options

    placed = []
    for c in courses:
        cid, preferred_sec = c['course_id'], c['section']
        placed_ok = False

        for sec_id, sec_sched in _all_sections(cid, preferred_sec):
            blockers = _conflict_indices(sec_sched, placed)

            # Place immediately if there are no conflicts
            if not blockers:
                placed.append({'course_id': cid, 'section': sec_id, 'schedule': sec_sched})
                placed_ok = True
                break

            # Try shifting the blocking course(s) to a different section
            limit = req.get('max_courses_per_day', 3)
            for b_idx in blockers:
                blocker = placed[b_idx]
                others = [p for i, p in enumerate(placed) if i != b_idx]

                for b_sec_id, b_sec_sched in _all_sections(blocker['course_id']):
                    if b_sec_id == blocker['section'] or _conflict_indices(b_sec_sched, others):
                        continue
                    
                    cand_blocker = {'course_id': blocker['course_id'], 'section': b_sec_id, 'schedule': b_sec_sched}
                    cand_current = {'course_id': cid, 'section': sec_id, 'schedule': sec_sched}
                    
                    # Apply swap if daily limits hold up
                    if not exceeds_daily_limit(others + [cand_blocker, cand_current], limit):
                        placed[b_idx] = cand_blocker
                        if not _conflict_indices(sec_sched, placed):
                            placed.append(cand_current)
                            placed_ok = True
                            break
                        placed[b_idx] = blocker  # Revert if it didn't clear the path
                if placed_ok: break
        if placed_ok: continue

        # If still stuck, force placement and bump the least disruptive blocker
        best = min(_all_sections(cid, preferred_sec), key=lambda s: len(_conflict_indices(s[1], placed)), default=None)
        if not best:
            placed.append(copy.deepcopy(c))
            continue

        b_indices = _conflict_indices(best[1], placed)
        removed = [placed.pop(i) for i in sorted(b_indices, reverse=True)]
        placed.append({'course_id': cid, 'section': best[0], 'schedule': best[1]})

        # Attempt to reinsert displaced courses
        for rc in removed:
            reinserted = False
            for rsec_id, rsec_sched in _all_sections(rc['course_id'], rc['section']):
                if not _conflict_indices(rsec_sched, placed):
                    placed.append({'course_id': rc['course_id'], 'section': rsec_id, 'schedule': rsec_sched})
                    reinserted = True
                    break
            if not reinserted:
                placed.append(copy.deepcopy(rc))

    return placed

def _repair_if_needed(chrom: dict, catalog: dict, students: dict, max_attempts: int = 10):
    # Run the repair logic only if penalties exist
    for sid, sdata in chrom.items():
        req = students['students'][sid]
        courses = sdata['courses']
        
        limit = req.get('max_courses_per_day', 3)
        blocked = req['time_preferences']['blocked']['slots']
        
        if student_has_time_conflict(courses) or exceeds_daily_limit(courses, limit) or blocked_time_violated(courses, blocked):
            chrom[sid]['courses'] = repair_student_schedule(sid, courses, catalog, students, max_attempts)
            
    return chrom

def chromosome_fingerprint(chrom: dict):
    # Creates a unique identifier tuple for a schedule state
    return tuple(
        (sid, tuple(sorted((c['course_id'], c['section']) for c in sdata['courses'])))
        for sid, sdata in sorted(chrom.items())
    )