import random
import copy

def get_course_slots(catalog, course_id, section_id):
    """Finds the time slots for a specific course section."""
    for sec in catalog['courses'][course_id]['sections']:
        if sec['section_id'] == section_id:
            return copy.deepcopy(sec['schedule'])
            
    return []


def slots_overlap(sched_a, sched_b):
    """Checks if two course schedules clash at the same time."""
    set_a = {(s['day'], s['time']) for s in sched_a}
    set_b = {(s['day'], s['time']) for s in sched_b}
    
    return bool(set_a & set_b)


def student_has_time_conflict(course_list):
    """Checks every course in a student's list for any timing overlaps."""
    for i in range(len(course_list)):
        for j in range(i + 1, len(course_list)):
            
            if slots_overlap(
                course_list[i]['schedule'], 
                course_list[j]['schedule']
            ):
                return True
                
    return False


def courses_per_day(course_list):
    """Counts how many classes a student has scheduled for each day."""
    day_count = {}
    
    for c in course_list:
        days_seen = set()
        for slot in c['schedule']:
            d = slot['day']
            
            if d not in days_seen:
                days_seen.add(d)
                day_count[d] = day_count.get(d, 0) + 1
                
    return day_count


def exceeds_daily_limit(course_list, limit=3):
    """Checks if a student is registered for too many classes in one day."""
    counts = courses_per_day(course_list).values()
    
    for count in counts:
        if count > limit:
            return True
            
    return False


def blocked_time_violated(course_list, blocked_slots):
    """Ensures classes don't land on a student's 'blocked' personal time."""
    blocked_set = {(b['day'], b['time']) for b in blocked_slots}
    
    for c in course_list:
        for slot in c['schedule']:
            if (slot['day'], slot['time']) in blocked_set:
                return True
                
    return False


def prerequisites_satisfied(course_id, catalog, completed, co_enrolled=None):
    """Verifies if the student has taken (or is taking) the required prep courses."""
    prereqs = catalog['courses'][course_id].get('prerequisites', [])
    available = set(completed)
    
    if co_enrolled:
        available |= set(co_enrolled)
        
    return all(p in available for p in prereqs)


def validate_chromosome(chrom, catalog, students):
    """Runs a full rule-check on the schedule to find any issues."""
    violations = {}
    
    for sid, sdata in chrom.items():
        vlist = []
        req = students['students'][sid]
        courses = sdata['courses']

        # Credit Hour Check
        total_credits = sum(
            catalog['courses'][c['course_id']]['credits'] 
            for c in courses
        )
        if total_credits != req['required_credits']:
            vlist.append(f"Credits: {total_credits} instead of {req['required_credits']}")

        # Time Conflict Check
        if student_has_time_conflict(courses):
            vlist.append("Time conflict detected")

        # Daily Load Check
        day_limit = req.get('max_courses_per_day', 3)
        if exceeds_daily_limit(courses, day_limit):
            vlist.append("Exceeds max courses per day")

        # Blocked Schedule Check
        blocked = req['time_preferences']['blocked']['slots']
        if blocked_time_violated(courses, blocked):
            vlist.append("Class during blocked time")

        # Prerequisites Check
        history = set(req['completed_courses'])
        current = [c['course_id'] for c in courses]
        for c in courses:
            if not prerequisites_satisfied(c['course_id'], catalog, history, current):
                vlist.append(f"Prereq not met for {c['course_id']}")

        if vlist:
            violations[sid] = vlist

    return violations


def display_chromosome(chrom, catalog):
    """Prints a readable summary of the generated schedule."""
    for sid, sdata in chrom.items():
        print(f"\n  {sid}:")
        for c in sdata['courses']:
            info = catalog['courses'][c['course_id']]
            name = info['name']
            
            slots = ', '.join(
                f"{s['day'][:3]} {s['time']}:00" 
                for s in c['schedule']
            )
            print(f"    {c['course_id']} (sec {c['section']}) | {name} | {slots}")


def clone_chromosome(chrom):
    """Creates a deep copy of the schedule dictionary."""
    return copy.deepcopy(chrom)