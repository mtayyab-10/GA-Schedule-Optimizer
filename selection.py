import random
import copy

def _penalty(individual: dict, students: dict, catalog: dict) -> float:
    # Calculating penalties manually to prevent circular dependency issues.
    # This covers schedule overlaps, credit requirements, and prerequisites.
    from chromosome import (courses_per_day, prerequisites_satisfied)
    
    total = 0.0
    for sid, sdata in individual.items():
        req = students['students'][sid]
        courses = sdata['courses']
        
        # Identify overlapping time slots
        for i, course_a in enumerate(courses):
            for course_b in courses[i + 1:]:
                sched_a = {(s['day'], s['time']) for s in course_a['schedule']}
                sched_b = {(s['day'], s['time']) for s in course_b['schedule']}
                
                if sched_a & sched_b:
                    total += 1000
        
        # Check if the credit count matches the student's requirements
        creds = sum(catalog['courses'][c['course_id']]['credits'] for c in courses)
        if creds != req['required_credits']:
            total += 800
            
        # Ensure the daily course load isn't too heavy
        max_daily = req.get('max_courses_per_day', 3)
        for count in courses_per_day(courses).values():
            if count > max_daily:
                total += 500
                
        # Look for classes scheduled during the student's blocked hours
        blocked = {(b['day'], b['time']) for b in req['time_preferences']['blocked']['slots']}
        for c in courses:
            for slot in c['schedule']:
                if (slot['day'], slot['time']) in blocked:
                    total += 1000
                    
        # Check if all course prerequisites are met
        completed = set(req['completed_courses'])
        current_ids = [c['course_id'] for c in courses]
        for c in courses:
            if not prerequisites_satisfied(c['course_id'], catalog, completed, current_ids):
                total += 1000
                
    return total

def roulette_selection(population: list, fitnesses: list) -> dict:
    # Using ranks instead of raw fitness to ensure outliers don't skew the results.
    n = len(population)
    ranked_indices = sorted(range(n), key=lambda i: fitnesses[i])
    
    ranks = [0] * n
    for rank, idx in enumerate(ranked_indices, start=1):
        ranks[idx] = rank

    total_rank = sum(ranks)
    pick = random.uniform(0, total_rank)
    current = 0.0
    
    for i, r in enumerate(ranks):
        current += r
        if current >= pick:
            return copy.deepcopy(population[i])
            
    return copy.deepcopy(population[-1])

def tournament_selection(population: list, fitnesses: list,
                          tournament_size: int = 5,
                          students: dict = None,
                          catalog: dict = None) -> dict:
    # Select a winner from a small group using the feasibility-first rule.
    indices = random.sample(range(len(population)), min(tournament_size, len(population)))

    def deb_rules(i):
        # A feasible schedule always beats an infeasible one.
        # Otherwise, the one with the lower penalty or higher fitness wins.
        if not students or not catalog:
            return (0, -fitnesses[i])
            
        penalty_score = _penalty(population[i], students, catalog)
        if penalty_score > 0:
            return (1, penalty_score)
            
        return (0, -fitnesses[i])

    winner_idx = min(indices, key=deb_rules)
    return copy.deepcopy(population[winner_idx])

def elitism_selection(population: list, fitnesses: list,
                       elite_rate: float = 0.10) -> list:
    # Pass the highest-performing individuals directly into the next generation.
    n_elite = max(1, int(len(population) * elite_rate))
    top_indices = sorted(range(len(population)), key=lambda i: fitnesses[i], reverse=True)
    
    return [copy.deepcopy(population[i]) for i in top_indices[:n_elite]]

def select_parent(population: list, fitnesses: list,
                   tournament_rate: float = 0.70,
                   tournament_size: int = 5,
                   students: dict = None,
                   catalog: dict = None) -> dict:
    # Mix tournament and roulette selection to balance competition and variety.
    if random.random() < tournament_rate:
        return tournament_selection(population, fitnesses, tournament_size, students, catalog)
    
    return roulette_selection(population, fitnesses)