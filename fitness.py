from chromosome import (
    student_has_time_conflict, courses_per_day,
    blocked_time_violated, prerequisites_satisfied
)

# ---------------------------------------------------------
# Scoring Components
# ---------------------------------------------------------

def _time_preference_score(student_id, courses, students):
    """Calculates how well the schedule matches a student's preferred hours."""
    req = students['students'][student_id]
    preferred = set(req['time_preferences']['preferred']['time_slots'])
    blocked = {
        (b['day'], b['time']) 
        for b in req['time_preferences']['blocked']['slots']
    }

    score = 0
    n = len(courses)
    if n == 0:
        return 0.0

    for c in courses:
        for slot in c['schedule']:
            # Reward for preferred times, punish for blocked ones
            if slot['time'] in preferred:
                score += 1
            if (slot['day'], slot['time']) in blocked:
                score -= 1

    # Special case: S5 really hates 8 AM classes
    special = req.get('special_constraints', {})
    if special.get('avoid_early'):
        penalty_time = special.get('penalty_time', 8)
        for c in courses:
            for slot in c['schedule']:
                if slot['time'] == penalty_time:
                    score -= 0.5

    # Map the score to a 0 to 1 range
    raw = (score + n) / (2 * n)
    return max(0.0, min(1.0, raw))


def _gap_score(courses):
    """Measures how 'compact' the schedule is to avoid long gaps between classes."""
    day_hours = {}
    for c in courses:
        for slot in c['schedule']:
            d = slot['day']
            day_hours.setdefault(d, set()).add(slot['time'])

    total_gap = 0
    max_gap = 0
    
    for d, hours in day_hours.items():
        if len(hours) < 2:
            continue
            
        first = min(hours)
        last = max(hours)
        span = last - first + 1
        actual_classes = len(hours)
        
        total_gap += span - actual_classes
        max_gap += span - 1 

    if max_gap == 0:
        return 1.0
        
    return max(0.0, 1.0 - total_gap / max_gap)


def _friend_score(chrom, students, catalog):
    """Calculates the percentage of shared classes between friend pairs."""
    friend_pairs = students['friend_pairs']
    if not friend_pairs:
        return 1.0

    total_possible = 0
    total_shared = 0

    for s1, s2 in friend_pairs:
        if s1 not in chrom or s2 not in chrom:
            continue
            
        # Get set of (Course, Section) for both friends
        c1 = {(c['course_id'], c['section']) for c in chrom[s1]['courses']}
        c2 = {(c['course_id'], c['section']) for c in chrom[s2]['courses']}
        
        total_shared += len(c1 & c2)
        total_possible += min(len(c1), len(c2))

    if total_possible == 0:
        return 0.0
        
    return min(1.0, total_shared / total_possible)


def _workload_balance_score(student_id, courses, catalog):
    """Checks if a student has too many difficult classes on the same day."""
    day_difficulties = {}
    for c in courses:
        diff = catalog['courses'][c['course_id']]['difficulty']
        days_seen = set()
        for slot in c['schedule']:
            d = slot['day']
            if d not in days_seen:
                days_seen.add(d)
                day_difficulties.setdefault(d, []).append(diff)

    active_days = len(day_difficulties)
    if active_days == 0:
        return 1.0

    # Count days where student has 2 or more 'Hard' (difficulty 3) courses
    bad_days = sum(
        1 for diffs in day_difficulties.values()
        if sum(1 for x in diffs if x == 3) >= 2
    )
    
    return 1.0 - (bad_days / active_days)


def _lunch_score(courses, lunch_time=12, preferred_free=3):
    """Rewards schedules that keep the 12 PM hour free for lunch."""
    busy_lunch_days = set()
    for c in courses:
        for slot in c['schedule']:
            if slot['time'] == lunch_time:
                busy_lunch_days.add(slot['day'])

    # Standard school week is 5 days
    free_days = 5 - len(busy_lunch_days)
    return min(1.0, free_days / preferred_free)


# ---------------------------------------------------------
# Penalty System
# ---------------------------------------------------------

def _compute_penalties(chrom, students, catalog):
    """Applies heavy point deductions for violating hard rules."""
    total_penalty = 0.0

    for sid, sdata in chrom.items():
        req = students['students'][sid]
        courses = sdata['courses']
        completed = set(req['completed_courses'])

        # Time Clashes: -1000 per pair
        for i in range(len(courses)):
            for j in range(i + 1, len(courses)):
                sa = {(s['day'], s['time']) for s in courses[i]['schedule']}
                sb = {(s['day'], s['time']) for s in courses[j]['schedule']}
                if sa & sb:
                    total_penalty += 1000

        # Wrong Credit Count: -800
        current_credits = sum(
            catalog['courses'][c['course_id']]['credits']
            for c in courses
        )
        if current_credits != req['required_credits']:
            total_penalty += 800

        # Over-scheduling: -500 per day over the limit
        for day, count in courses_per_day(courses).items():
            if count > req.get('max_courses_per_day', 3):
                total_penalty += 500

        # Blocked Slots: -1000 per violation
        blocked = {(b['day'], b['time']) for b in req['time_preferences']['blocked']['slots']}
        for c in courses:
            for slot in c['schedule']:
                if (slot['day'], slot['time']) in blocked:
                    total_penalty += 1000

        # Missing Prerequisites: -1000
        enrolled_ids = [c['course_id'] for c in courses]
        for c in courses:
            if not prerequisites_satisfied(c['course_id'], catalog, completed, enrolled_ids):
                total_penalty += 1000

    return total_penalty


# ---------------------------------------------------------
# Master Fitness Logic
# ---------------------------------------------------------

DEFAULT_WEIGHTS = {
    'time_preference': 0.30,
    'gap_minimization': 0.25,
    'friend_satisfaction': 0.20,
    'workload_balance': 0.15,
    'lunch_break': 0.10,
}

def calculate_fitness(chrom, students, catalog, weights=None):
    """The main function used by the GA to rank the schedule quality."""
    if weights is None:
        weights = DEFAULT_WEIGHTS

    # Accumulate scores across all students
    s_time = 0.0
    s_gap = 0.0
    s_workload = 0.0
    s_lunch = 0.0
    n = len(chrom)

    for sid, sdata in chrom.items():
        courses = sdata['courses']
        s_time += _time_preference_score(sid, courses, students)
        s_gap += _gap_score(courses)
        s_workload += _workload_balance_score(sid, courses, catalog)
        s_lunch += _lunch_score(courses)

    # Average these scores
    s_time /= n
    s_gap /= n
    s_workload /= n
    s_lunch /= n

    # Friend satisfaction is calculated once for the whole group
    s_friend = _friend_score(chrom, students, catalog)

    # Final weighted sum minus penalties
    score = (
        weights['time_preference']    * s_time +
        weights['gap_minimization']   * s_gap +
        weights['friend_satisfaction'] * s_friend +
        weights['workload_balance']   * s_workload +
        weights['lunch_break']        * s_lunch
    )

    penalties = _compute_penalties(chrom, students, catalog)
    return score - penalties


def calculate_fitness_components(chrom, students, catalog):
    """Generates a detailed report for debugging or visualization."""
    n = len(chrom)
    s_time = s_gap = s_workload = s_lunch = 0.0
    
    for sid, sdata in chrom.items():
        courses = sdata['courses']
        s_time += _time_preference_score(sid, courses, students)
        s_gap += _gap_score(courses)
        s_workload += _workload_balance_score(sid, courses, catalog)
        s_lunch += _lunch_score(courses)
        
    s_time /= n
    s_gap /= n
    s_workload /= n
    s_lunch /= n
    
    s_friend = _friend_score(chrom, students, catalog)
    penalties = _compute_penalties(chrom, students, catalog)

    total_weighted = (
        0.30*s_time + 0.25*s_gap + 0.20*s_friend +
        0.15*s_workload + 0.10*s_lunch
    )

    return {
        'time_preference': round(s_time, 4),
        'gap_minimization': round(s_gap, 4),
        'friend_satisfaction': round(s_friend, 4),
        'workload_balance': round(s_workload, 4),
        'lunch_break': round(s_lunch, 4),
        'penalties': round(penalties, 2),
        'weighted_score': round(total_weighted, 4),
        'total_fitness': round(total_weighted - penalties, 4)
    }