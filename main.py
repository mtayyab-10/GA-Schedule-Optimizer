import random
import time
import copy
import os
import json
import statistics
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from utils import load_data, compute_diversity
from population_init import initialise_population
from fitness import calculate_fitness, calculate_fitness_components
from selection import select_parent, elitism_selection
from operators import crossover, mutate

class GAStats:
    def __init__(self):
        # Track the GA's performance history across generations
        self.best_per_gen, self.avg_per_gen = [], []
        self.worst_per_gen, self.diversity_per_gen = [], []
        self.mutation_rates_history = []

    def record(self, fitnesses, diversity, mut_rates):
        # Snapshot the current generation's performance and settings
        self.best_per_gen.append(max(fitnesses))
        self.avg_per_gen.append(sum(fitnesses) / len(fitnesses))
        self.worst_per_gen.append(min(fitnesses))
        self.diversity_per_gen.append(diversity)
        self.mutation_rates_history.append(copy.copy(mut_rates))

def _check_convergence(best_history, patience=40, threshold=0.001):
    # Keep going if we haven't even hit the patience limit yet
    if len(best_history) < (patience + 1): return False
    
    starting_point = best_history[-(patience + 1)]
    if starting_point == 0: return False
    
    # See if the top score has essentially flatlined over the recent window
    recent_best = max(best_history[-patience:])
    return ((recent_best - starting_point) / abs(starting_point)) < threshold

def _check_similarity(fitnesses, threshold=0.85, tolerance=0.02):
    if not fitnesses: return False
    
    # Find the middle-of-the-pack score to compare against
    median = sorted(fitnesses)[len(fitnesses) // 2]
    if median == 0: return False
    
    # Count how many schedules are basically clones of the median
    matches = sum(1 for f in fitnesses if abs(f - median) / (abs(median) + 1e-9) <= tolerance)
    return (matches / len(fitnesses)) >= threshold

def _inject_diversity(population, fitnesses, catalog, students, inject_rate=0.20):
    from population_init import _create_individual
    
    # Identify the weakest performers and replace them with totally random new schedules
    count = max(1, int(len(population) * inject_rate))
    losers = sorted(range(len(population)), key=fitnesses.__getitem__)
    
    for idx in losers[:count]:
        population[idx] = _create_individual(catalog, students, mode='random')
        
    return population

def run_ga(catalog, students, config, seed=None, run_id=0, verbose=True):
    if seed is not None: random.seed(seed)

    # Break out config elements to avoid messy lookups later
    pop_cfg, sel_cfg, cx_cfg = config['population'], config['selection'], config['crossover']
    mut_cfg, term_cfg, div_cfg = config['mutation'], config['termination'], config['diversity']

    # Set up the starting room of schedules
    population = initialise_population(
        catalog, students, pop_size=pop_cfg['size'], strategy_rates=pop_cfg['initialization_strategy']
    )

    current_mut_rates = dict(mut_cfg['base_rates'])
    stats = GAStats()
    best_ever_chrom, best_ever_fit = None, float('-inf')
    start_clock = time.time()

    for gen in range(term_cfg['max_generations']):
        # Score everyone
        fitnesses = [calculate_fitness(ind, students, catalog) for ind in population]

        # Find the winner of this round and see if they beat the all-time high score
        top_idx = max(range(len(fitnesses)), key=fitnesses.__getitem__)
        if fitnesses[top_idx] > best_ever_fit:
            best_ever_fit = fitnesses[top_idx]
            best_ever_chrom = copy.deepcopy(population[top_idx])

        # Log current metrics
        current_diversity = compute_diversity(population)
        stats.record(fitnesses, current_diversity, current_mut_rates)

        if verbose and (gen % config['logging']['console']['frequency'] == 0):
            print(f"[Run {run_id}] Gen {gen:3d} | Best: {fitnesses[top_idx]:8.4f} | Avg: {sum(fitnesses)/len(fitnesses):8.4f} | Diversity: {current_diversity:.2%}")

        # Stop early if the algorithm is stuck in a rut
        if _check_convergence(stats.best_per_gen, term_cfg['convergence']['patience'], term_cfg['convergence']['improvement_threshold']):
            if verbose: print(f"[Run {run_id}] Stopping early: Hit convergence at gen {gen}")
            break

        if gen > 20 and _check_similarity(fitnesses, term_cfg['similarity']['threshold'], term_cfg['similarity']['tolerance']):
            if verbose: print(f"[Run {run_id}] Stopping early: High similarity at gen {gen}")
            break

        # If schedules are looking too similar, shake things up to explore new ideas
        if gen % div_cfg['maintenance']['check_interval'] == 0 and current_diversity < div_cfg['maintenance']['low_threshold']:
            if verbose: print(f"[Run {run_id}] Low diversity ({current_diversity:.2%}) — Injecting fresh blood")
            population = _inject_diversity(population, fitnesses, catalog, students, div_cfg['maintenance']['injection_rate'])
            for key in current_mut_rates:
                current_mut_rates[key] = min(current_mut_rates[key] * mut_cfg['adaptive']['rate_multiplier'], 0.8)

        # Keep the absolute best schedules untouched for the next generation
        rate = pop_cfg['elitism']['rate'] if pop_cfg['elitism']['enabled'] else 0.0
        new_generation = list(elitism_selection(population, fitnesses, rate))
        
        prob_cx = cx_cfg['probability']
        weights_cx = (cx_cfg['operators']['single_point']['weight'], cx_cfg['operators']['uniform']['weight'], cx_cfg['operators']['course_based']['weight'])

        # Fill the rest of the room by breeding parents
        while len(new_generation) < pop_cfg['size']:
            p1 = select_parent(population, fitnesses, sel_cfg['tournament']['rate'], sel_cfg['tournament']['tournament_size'], students, catalog)
            p2 = select_parent(population, fitnesses, sel_cfg['tournament']['rate'], sel_cfg['tournament']['tournament_size'], students, catalog)

            kid_1, kid_2 = crossover(p1, p2, catalog, students, prob_cx, weights_cx)
            
            new_generation.append(mutate(kid_1, catalog, students, current_mut_rates))
            if len(new_generation) < pop_cfg['size']:
                new_generation.append(mutate(kid_2, catalog, students, current_mut_rates))

        population = new_generation[:pop_cfg['size']]

    return {
        'best_chromosome': best_ever_chrom, 'best_fitness': best_ever_fit,
        'stats': stats, 'elapsed': time.time() - start_clock,
        'convergence_gen': len(stats.best_per_gen), 'run_id': run_id,
    }

def run_experiment(catalog, students, config, n_runs=10, base_seed=42):
    all_runs = []
    for i in range(n_runs):
        print(f"\n{'='*60}\n   RUN {i + 1}/{n_runs}  (seed={base_seed + i})\n{'='*60}")
        result = run_ga(catalog, students, config, seed=base_seed + i, run_id=i + 1, verbose=True)
        all_runs.append(result)
        print(f"   -> Best fitness: {result['best_fitness']:.4f}  ({result['elapsed']:.1f}s, {result['convergence_gen']} gens)")

    # Crunch numbers across all runs
    final_scores = [r['best_fitness'] for r in all_runs]
    avg_score = sum(final_scores) / len(final_scores)
    std_dev = statistics.stdev(final_scores) if len(final_scores) > 1 else 0
    avg_conv = sum(r['convergence_gen'] for r in all_runs) / n_runs

    print(f"\n{'='*60}\nEXPERIMENT SUMMARY ({n_runs} runs)\n{'='*60}")
    print(f"Best result:      {max(final_scores):.4f}\nAverage result:   {avg_score:.4f}")
    print(f"Std dev:          {std_dev:.4f}\nWorst result:     {min(final_scores):.4f}")
    print(f"Avg conv. gen:    {avg_conv:.1f}\n{'='*60}\n")

    return {
        'results': all_runs, 'best': max(all_runs, key=lambda r: r['best_fitness']),
        'summary': {'best': max(final_scores), 'avg': avg_score, 'std': std_dev, 'worst': min(final_scores), 'avg_convergence_gen': avg_conv}
    }

def plot_convergence(experiment_results, save_path='plots/convergence.png'):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(10, 6))

    # Plot ghost lines for every single run
    for res in experiment_results['results']:
        x = range(len(res['stats'].best_per_gen))
        plt.plot(x, res['stats'].best_per_gen, alpha=0.2, color='green')
        plt.plot(x, res['stats'].avg_per_gen,  alpha=0.2, color='blue')

    # Highlight the absolute best run in bold
    top = experiment_results['best']['stats']
    x_range = range(len(top.best_per_gen))
    plt.plot(x_range, top.best_per_gen, color='green', linewidth=2, label='Best (Top Run)')
    plt.plot(x_range, top.avg_per_gen,  color='blue',  linewidth=2, label='Avg (Top Run)')
    plt.plot(x_range, top.worst_per_gen, color='red',  linewidth=2, label='Worst (Top Run)')

    plt.xlabel('Generation'); plt.ylabel('Fitness Score')
    plt.title('Convergence Analysis — All Experimental Runs')
    plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(save_path, dpi=150); plt.close()

def plot_diversity(experiment_results, save_path='plots/diversity.png'):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(10, 4))

    top_run_div = experiment_results['best']['stats'].diversity_per_gen
    plt.plot(range(len(top_run_div)), top_run_div, color='purple', linewidth=2)
    plt.axhline(y=0.30, color='red', linestyle='--', label='Warning Threshold (30%)')
    
    plt.xlabel('Generation'); plt.ylabel('Diversity Score (% Unique)')
    plt.title('Population Diversity Over Time (Best Run Only)')
    plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(save_path, dpi=150); plt.close()

def display_schedule(chrom, students, catalog):
    print("\n" + "="*80 + "\n   FINAL WINNING SCHEDULE\n" + "="*80)

    for sid, sdata in chrom.items():
        s_info = students['students'][sid]
        print(f"\n{'-'*70}\n   {sid} ({s_info['name']}) | Year {s_info['year']} | Social Circle: {s_info['friends']}\n{'-'*70}")
        
        total_creds = 0
        diff_labels = {1: 'Easy', 2: 'Med', 3: 'Hard'}
        
        for c in sdata['courses']:
            info = catalog['courses'][c['course_id']]
            times = [f"{s['day'][:3]} {s['time']}:00" for s in c['schedule']]
            print(f"   {c['course_id']:<6} | Sec {c['section']} | {info['name']:<35} | {diff_labels[info['difficulty']]:<4} | {', '.join(times)}")
            total_creds += info['credits']
            
        print(f"   Total credits: {total_creds}")

    # Build and print a calendar view
    print("\n" + "="*80 + "\n   WEEKLY OVERVIEW\n" + "="*80)
    days, hours = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday'], list(range(8, 18))
    grid = {(d, h): [] for d in days for h in hours}
            
    for sid, sdata in chrom.items():
        for c in sdata['courses']:
            for slot in c['schedule']:
                grid[(slot['day'], slot['time'])].append(f"{sid}:{c['course_id']}")

    header = f"{'Time':<8}" + "".join(f"{d[:3]:<20}" for d in days)
    print(header + "\n" + "-" * len(header))
    
    for h in hours:
        row = f"{h}:00    " + "".join(f"{', '.join(grid[(d, h)])[:18]:<20}" for d in days)
        print(row)

    # Check how often friends are in the same class
    print("\n" + "="*80 + "\n   FRIENDSHIP AUDIT\n" + "="*80)
    for a, b in [('S1', 'S3'), ('S2', 'S4'), ('S3', 'S5')]:
        matches = {(c['course_id'], c['section']) for c in chrom[a]['courses']} & {(c['course_id'], c['section']) for c in chrom[b]['courses']}
        print(f"   {a} and {b}: Shared {len(matches)} class(es) -> {[m[0] for m in matches]}")

    print("\n" + "="*80 + "\n   FITNESS SCORE BREAKDOWN\n" + "="*80)
    for key, value in calculate_fitness_components(chrom, students, catalog).items():
        print(f"   {key:<25}: {value}")
    print("="*80)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='GA-based Course Scheduling')
    parser.add_argument('--catalog',  default='course_catalog.json')
    parser.add_argument('--students', default='student_requirements.json')
    parser.add_argument('--config',   default='config.yaml')
    parser.add_argument('--runs',     type=int, default=10)
    parser.add_argument('--seed',     type=int, default=42)
    parser.add_argument('--single',   action='store_true')
    args = parser.parse_args()

    cat_data, stu_data, cfg_data = load_data(args.catalog, args.students, args.config)

    for folder in ['plots', 'results', 'logs', 'output']:
        os.makedirs(folder, exist_ok=True)

    if args.single:
        one_run = run_ga(cat_data, stu_data, cfg_data, seed=args.seed, run_id=1)
        display_schedule(one_run['best_chromosome'], stu_data, cat_data)
    else:
        full_exp = run_experiment(cat_data, stu_data, cfg_data, n_runs=args.runs, base_seed=args.seed)
        display_schedule(full_exp['best']['best_chromosome'], stu_data, cat_data)
        plot_convergence(full_exp)
        plot_diversity(full_exp)

        with open('results/summary.json', 'w') as f:
            json.dump(full_exp['summary'], f, indent=2)
        print("\n[Done] Experiment results saved to the results/ folder.")