import random
import copy
from chromosome import prerequisites_satisfied, get_course_slots
from utils import get_valid_sections, repair_student_schedule, pick_section

def _build_student_schedule(student_id: str, catalog: dict,
                            students: dict, mode: str = 'random',
                            friend_sections: dict = None) -> list:
    # Pull student requirements and their past history
    req = students['students'][student_id]
    completed = set(req['completed_courses'])
    preferred_times = set(req['time_preferences']['preferred']['time_slots'])

    # Organize core vs elective choices
    required_core = list(req['required_courses']['core'])
    n_electives = req['required_courses']['electives']
    elective_pool = list(req['required_courses']['elective_pool'])

    co_enrolled = required_core + elective_pool
    
    # Filter the elective pool based on what the student is actually allowed to take
    valid_electives = []
    for cid in elective_pool:
        if prerequisites_satisfied(cid, catalog, completed, co_enrolled):
            valid_electives.append(cid)
            
    random.shuffle(valid_electives)
    schedule = []

    def _score_section(cid, sec_id):
        # We want to see how well a section fits the student's preferred morning/evening slots
        count = 0
        for s in get_course_slots(catalog, cid, sec_id):
            if s['time'] in preferred_times:
                count += 1
        return count

    def try_assign(cid, preferred_sec=None):
        # First attempt to find a section that follows all rules including daily limits
        valid = get_valid_sections(cid, catalog, student_id, students, schedule)

        if not valid:
            # If we can't find a "perfect" fit, we relax rules but still avoid blocked times
            blocked_set = set()
            for b in req['time_preferences']['blocked']['slots']:
                blocked_set.add((b['day'], b['time']))
            
            for sec in catalog['courses'][cid]['sections']:
                sched = sec['schedule']
                
                # Skip if this section hits a student's blocked time (e.g., a job)
                if any((s['day'], s['time']) in blocked_set for s in sched):
                    continue
                
                # Check for hard overlap with already picked courses
                has_conflict = False
                for ex in schedule:
                    for s1 in sched:
                        for s2 in ex['schedule']:
                            if s1['day'] == s2['day'] and s1['time'] == s2['time']:
                                has_conflict = True
                
                if has_conflict:
                    continue
                
                valid = [sec['section_id']]
                break

        if not valid:
            return False

        # Determine which section to pick based on the initialization strategy
        if mode == 'time_greedy':
            # Pick from the top 3 sections that fit the student's preferred hours
            scored = sorted(valid, key=lambda s: _score_section(cid, s), reverse=True)
            top3 = scored[:3]
            chosen = random.choice(top3)

        elif mode == 'friend_greedy' and friend_sections and cid in friend_sections:
            # Try to pick the same section as a friend
            hint = friend_sections[cid]
            if hint in valid:
                chosen = hint
            else:
                chosen = random.choice(valid)

        else:
            # Fallback to random selection
            if preferred_sec and preferred_sec in valid:
                chosen = preferred_sec
            else:
                chosen = random.choice(valid)

        schedule.append({
            'course_id': cid,
            'section': chosen,
            'schedule': get_course_slots(catalog, cid, chosen)
        })
        return True

    # Process core courses first since they are non-negotiable
    for cid in required_core:
        if not prerequisites_satisfied(cid, catalog, completed, required_core + elective_pool):
            continue
        try_assign(cid)

    # Fill remaining slots with electives until the credit requirement is met
    used = 0
    for cid in valid_electives:
        if used >= n_electives:
            break
        if try_assign(cid):
            used += 1

    return schedule

def _create_individual(catalog: dict, students: dict,
                        mode: str = 'random',
                        friend_hints: dict = None) -> dict:
    # Assemble a full schedule for every student in the system
    chrom = {}
    for sid in students['students']:
        if friend_hints:
            hints = friend_hints.get(sid, {})
        else:
            hints = {}
            
        chrom[sid] = {
            'courses': _build_student_schedule(
                sid, catalog, students, mode=mode,
                friend_sections=hints
            )
        }
    return chrom

def _build_friend_hints(catalog: dict, students: dict) -> dict:
    # Identify pairs of students who want to take classes together
    pairs_data = students.get('friend_pairs', [['S1','S3'], ['S2','S4'], ['S3','S5']])
    friend_pairs = []
    for p in pairs_data:
        friend_pairs.append(tuple(p))
        
    hints = {}
    for sid in students['students']:
        hints[sid] = {}

    for s1, s2 in friend_pairs:
        req1 = students['students'][s1]
        req2 = students['students'][s2]
        
        all1 = req1['required_courses']['core'] + req1['required_courses']['elective_pool']
        all2 = req2['required_courses']['core'] + req2['required_courses']['elective_pool']
        
        # Finding courses both friends are interested in
        shared = set(all1) & set(all2)

        for cid in shared:
            if cid not in catalog['courses']:
                continue
                
            sections = catalog['courses'][cid]['sections']
            
            # here Mapping out blocked times for both students
            blocked1 = set()
            for b in req1['time_preferences']['blocked']['slots']:
                blocked1.add((b['day'], b['time']))
                
            blocked2 = set()
            for b in req2['time_preferences']['blocked']['slots']:
                blocked2.add((b['day'], b['time']))

            # finding sections that work for both people's schedules
            ok_for_both = []
            for sec in sections:
                bad = False
                for s in sec['schedule']:
                    if (s['day'], s['time']) in blocked1 or (s['day'], s['time']) in blocked2:
                        bad = True
                
                if not bad:
                    ok_for_both.append(sec['section_id'])

            # If a common section exists, force them both to use it
            if ok_for_both:
                chosen = random.choice(ok_for_both)
            else:
                chosen = random.choice(sections)['section_id']

            hints[s1][cid] = chosen
            hints[s2][cid] = chosen

    return hints

def initialise_population(catalog: dict, students: dict,
                            pop_size: int = 60,
                            strategy_rates: dict = None,
                            max_retries: int = 20) -> list:
    # Default mix - some random, some focused on time, some on friends
    if strategy_rates is None:
        strategy_rates = {
            'random_valid': 0.40,
            'greedy_time': 0.40,
            'greedy_friend': 0.20
        }

    n_random = int(pop_size * strategy_rates['random_valid'])
    n_time = int(pop_size * strategy_rates['greedy_time'])
    n_friend = pop_size - n_random - n_time

    population = []

    # here i am Generating the requested mix of individuals
    for _ in range(n_random):
        population.append(_create_individual(catalog, students, mode='random'))

    for _ in range(n_time):
        population.append(_create_individual(catalog, students, mode='time_greedy'))

    for _ in range(n_friend):
        hints = _build_friend_hints(catalog, students)
        population.append(_create_individual(catalog, students, mode='friend_greedy', friend_hints=hints))

    # Shuffle so the initial population isn't grouped by strategy
    random.shuffle(population)
    
    print(f"[Init] Population size: {len(population)}")
    return population