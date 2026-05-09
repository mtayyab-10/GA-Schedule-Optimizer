import random
import copy
import os
import statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter

from utils import load_data, compute_diversity
from population_init import initialise_population, _create_individual
from fitness import calculate_fitness, calculate_fitness_components
from selection import select_parent, elitism_selection
from operators import (crossover, mutate,
                       single_point_crossover, uniform_crossover,
                       course_based_crossover, _section_change_mutation,
                       _course_swap_mutation, _time_slot_shift_mutation,
                       _friend_alignment_mutation)

def run_ga_with_tracking(catalog, students, config, seed=42, run_id=1):
    random.seed(seed)

    # Grab the config blocks we need to avoid messy lookups later
    pop_cfg, sel_cfg, cx_cfg, mut_cfg, term_cfg = (
        config['population'], config['selection'], config['crossover'], 
        config['mutation'], config['termination']
    )

    population = initialise_population(
        catalog, students, pop_size=pop_cfg['size'], 
        strategy_rates=pop_cfg['initialization_strategy']
    )

    mut_rates = dict(mut_cfg['base_rates'])

    # Trackers to see which genetic operators are pulling their weight
    cx_usage = Counter()
    cx_success = Counter()
    mut_usage = Counter()
    mut_success = Counter()

    stats = {'best': [], 'avg': [], 'worst': [], 'div': [], 'mut_hist': []}
    best_fitness, best_chromosome, no_improve = float('-inf'), None, 0

    for gen in range(term_cfg['max_generations']):
        fitnesses = [calculate_fitness(ind, students, catalog) for ind in population]
        
        gen_best_idx = max(range(len(fitnesses)), key=fitnesses.__getitem__)
        gen_best = fitnesses[gen_best_idx]

        # Save the best schedule if we found a new high score
        if gen_best > best_fitness:
            best_fitness = gen_best
            best_chromosome = copy.deepcopy(population[gen_best_idx])
            no_improve = 0
        else:
            no_improve += 1

        diversity = compute_diversity(population)
        stats['best'].append(gen_best)
        stats['avg'].append(sum(fitnesses) / len(fitnesses))
        stats['worst'].append(min(fitnesses))
        stats['div'].append(diversity)
        stats['mut_hist'].append(copy.copy(mut_rates))

        # Stop early if we've flatlined or the population became clones of each other
        if no_improve >= term_cfg['convergence']['patience']: break
        if gen > 20:
            median = sorted(fitnesses)[len(fitnesses) // 2]
            similar = sum(1 for f in fitnesses if abs(f - median) / (abs(median) + 1e-9) <= 0.02)
            if similar / len(fitnesses) >= 0.85: break

        # If schedules look too similar, inject fresh random ones and bump mutations
        if gen % 10 == 0 and diversity < 0.30:
            n_inject = max(1, int(len(population) * 0.20))
            ranked = sorted(range(len(population)), key=fitnesses.__getitem__)
            for idx in ranked[:n_inject]:
                population[idx] = _create_individual(catalog, students, 'random')
            for k in mut_rates:
                mut_rates[k] = min(mut_rates[k] * 1.5, 0.8)

        # Pass the top tier directly to the next generation
        new_pop = list(elitism_selection(population, fitnesses, pop_cfg['elitism']['rate']))
        
        cx_prob = cx_cfg['probability']
        w = (cx_cfg['operators']['single_point']['weight'],
             cx_cfg['operators']['uniform']['weight'],
             cx_cfg['operators']['course_based']['weight'])

        while len(new_pop) < pop_cfg['size']:
            # Pick parents via tournament selection
            p1 = select_parent(population, fitnesses, sel_cfg['tournament']['rate'], sel_cfg['tournament']['tournament_size'], students, catalog)
            p2 = select_parent(population, fitnesses, sel_cfg['tournament']['rate'], sel_cfg['tournament']['tournament_size'], students, catalog)
            parent_best = max(calculate_fitness(p1, students, catalog), calculate_fitness(p2, students, catalog))

            # Try to cross them over to make better children
            if random.random() <= cx_prob:
                r = random.random()
                if r < w[0]: c1, c2, op = *single_point_crossover(p1, p2, catalog, students), 'single_point'
                elif r < w[0] + w[1]: c1, c2, op = *uniform_crossover(p1, p2, catalog, students), 'uniform'
                else: c1, c2, op = *course_based_crossover(p1, p2, catalog, students), 'course_based'
                
                cx_usage[op] += 1
                if max(calculate_fitness(c1, students, catalog), calculate_fitness(c2, students, catalog)) > parent_best:
                    cx_success[op] += 1
            else:
                c1, c2 = copy.deepcopy(p1), copy.deepcopy(p2)

            # Mutate child 1 and track which tweaks actually improved fitness
            before = calculate_fitness(c1, students, catalog)
            c1_mut, applied = copy.deepcopy(c1), []
            
            mutations = [
                ('section_change', _section_change_mutation, mut_rates.get('section_change', 0.12)),
                ('course_swap', _course_swap_mutation, mut_rates.get('course_swap', 0.10)),
                ('time_shift', _time_slot_shift_mutation, mut_rates.get('time_shift', 0.08)),
                ('friend_align', _friend_alignment_mutation, mut_rates.get('friend_align', 0.15))
            ]
            
            for op_name, func, rate in mutations:
                if random.random() < rate:
                    c1_mut = func(c1_mut, catalog, students)
                    applied.append(op_name)
                    
            after = calculate_fitness(c1_mut, students, catalog)
            for op in applied:
                mut_usage[op] += 1
                if after > before: mut_success[op] += 1
            
            new_pop.append(c1_mut)
            if len(new_pop) < pop_cfg['size']: new_pop.append(c2)

        population = new_pop[:pop_cfg['size']]

    return {
        'best': best_fitness, 'best_chromosome': best_chromosome,
        'best_stats': stats['best'], 'avg_stats': stats['avg'],
        'worst_stats': stats['worst'], 'div_stats': stats['div'],
        'mut_rate_hist': stats['mut_hist'],
        'cx_usage': cx_usage, 'cx_success': cx_success,
        'mut_usage': mut_usage, 'mut_success': mut_success,
        'generations': len(stats['best'])
    }

def operator_analysis(all_results: list):
    print("\n" + "="*70 + "\n  OPERATOR ANALYSIS\n" + "="*70)

    # Roll up the stats across every run
    cx_use = Counter()
    cx_win = Counter()
    mut_use = Counter()
    mut_win = Counter()

    for r in all_results:
        cx_use.update(r['cx_usage'])
        cx_win.update(r['cx_success'])
        mut_use.update(r['mut_usage'])
        mut_win.update(r['mut_success'])

    print("\n--- Crossover Operators ---")
    print(f"{'Operator':<20} {'Used':>8} {'Success':>8} {'Rate':>8}\n" + "-"*48)
    for op in ['single_point', 'uniform', 'course_based']:
        u, s = cx_use[op], cx_win[op]
        print(f"{op:<20} {u:>8} {s:>8} {s/u if u > 0 else 0:>7.1%}")
    best_cx = max(['single_point', 'uniform', 'course_based'], key=lambda k: cx_win[k] / max(cx_use[k], 1))
    print(f"\n  → Best crossover operator: {best_cx}")

    print("\n--- Mutation Operators ---")
    print(f"{'Operator':<22} {'Used':>8} {'Success':>8} {'Rate':>8}\n" + "-"*50)
    for op in ['section_change', 'course_swap', 'time_shift', 'friend_align']:
        u, s = mut_use[op], mut_win[op]
        print(f"{op:<22} {u:>8} {s:>8} {s/u if u > 0 else 0:>7.1%}")
    best_mut = max(['section_change', 'course_swap', 'time_shift', 'friend_align'], key=lambda k: mut_win[k] / max(mut_use[k], 1))
    print(f"\n  → Best mutation operator: {best_mut}")

    # Show a snapshot of how mutation rates scaled during the first run
    if all_results and len(all_results[0]['mut_rate_hist']) > 1:
        hist = all_results[0]['mut_rate_hist']
        print("\n--- Adaptive Mutation Rates (Run 1) ---")
        print(f"{'Gen':<6}" + "".join(f"{k:>18}" for k in hist[0]))
        for g in range(0, len(hist), max(1, len(hist)//6)):
            print(f"{g:<6}" + "".join(f"{v:>18.4f}" for v in hist[g].values()))

def plot_all(all_results: list, save_dir: str = 'plots'):
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    max_gens = max(len(r['best_stats']) for r in all_results)

    # Pad out the arrays so we can average runs of different lengths
    pad = lambda lst, l: lst + [lst[-1] if lst else 0] * (l - len(lst))
    
    bests = [pad(r['best_stats'], max_gens) for r in all_results]
    avgs = [pad(r['avg_stats'], max_gens) for r in all_results]
    worsts = [pad(r['worst_stats'], max_gens) for r in all_results]
    divs = [pad(r['div_stats'], max_gens) for r in all_results]

    mean_best = [statistics.mean(x) for x in zip(*bests)]
    mean_avg = [statistics.mean(x) for x in zip(*avgs)]
    mean_worst = [statistics.mean(x) for x in zip(*worsts)]
    std_best = [statistics.stdev(x) if len(x) > 1 else 0 for x in zip(*bests)]
    mean_div = [statistics.mean(x) for x in zip(*divs)]
    gens = range(max_gens)

    # Convergence plot
    ax = axes[0]
    ax.plot(gens, mean_best, color='green', lw=2, label='Best')
    ax.plot(gens, mean_avg, color='blue', lw=2, label='Average')
    ax.plot(gens, mean_worst, color='red', lw=2, label='Worst')
    ax.fill_between(gens, [m-s for m,s in zip(mean_best, std_best)], [m+s for m,s in zip(mean_best, std_best)], alpha=0.2, color='green', label='±1 std (best)')
    ax.set(xlabel='Generation', ylabel='Fitness', title='Convergence — Mean over 10 Runs')
    ax.legend(); ax.grid(True, alpha=0.3)

    # Diversity plot
    ax2 = axes[1]
    ax2.plot(gens, mean_div, color='purple', lw=2, label='Diversity')
    ax2.axhline(0.30, color='red', ls='--', lw=1, label='30% threshold')
    ax2.set(xlabel='Generation', ylabel='Diversity', title='Population Diversity — Mean over 10 Runs', ylim=(0, 1))
    ax2.legend(); ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'convergence_and_diversity.png'), dpi=150)
    plt.close()
    print("[Plot] convergence_and_diversity.png saved")

    # Success rate bar charts
    cx_use = Counter()
    cx_win = Counter()
    mut_use = Counter()
    mut_win = Counter()
    for r in all_results:
        cx_use.update(r['cx_usage']); cx_win.update(r['cx_success'])
        mut_use.update(r['mut_usage']); mut_win.update(r['mut_success'])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    cx_ops = list(cx_use.keys())
    cx_rates = [cx_win[k] / cx_use[k] if cx_use[k] > 0 else 0 for k in cx_ops]
    axes[0].bar(cx_ops, cx_rates, color=['#2196F3', '#4CAF50', '#FF9800'])
    axes[0].set(title='Crossover Success Rates', ylabel='Success Rate', ylim=(0, 1))
    for i, v in enumerate(cx_rates): axes[0].text(i, v + 0.01, f'{v:.1%}', ha='center', fontsize=10)
    axes[0].grid(True, axis='y', alpha=0.3)

    mut_ops = list(mut_use.keys())
    mut_rates = [mut_win[k] / mut_use[k] if mut_use[k] > 0 else 0 for k in mut_ops]
    axes[1].bar(mut_ops, mut_rates, color=['#9C27B0', '#F44336', '#00BCD4', '#8BC34A'])
    axes[1].set(title='Mutation Success Rates', ylabel='Success Rate', ylim=(0, 1))
    for i, v in enumerate(mut_rates): axes[1].text(i, v + 0.01, f'{v:.1%}', ha='center', fontsize=10)
    axes[1].grid(True, axis='y', alpha=0.3)

    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'operator_analysis.png'), dpi=150)
    plt.close()
    print("[Plot] operator_analysis.png saved")

    # Fitness consistency across runs
    fig, ax = plt.subplots(figsize=(10, 4))
    run_bests = [r['best'] for r in all_results]
    mean_run = statistics.mean(run_bests)
    
    ax.bar([f"Run {i+1}" for i in range(len(all_results))], run_bests, 
           color=['#4CAF50' if f == max(run_bests) else '#2196F3' for f in run_bests])
    ax.axhline(mean_run, color='red', ls='--', lw=1.5, label=f'Mean = {mean_run:.4f}')
    ax.set(title='Best Fitness per Run', ylabel='Fitness', ylim=(min(run_bests)*0.98, max(run_bests)*1.02))
    ax.legend(); ax.grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'per_run_fitness.png'), dpi=150)
    plt.close()
    print("[Plot] per_run_fitness.png saved")

def visualise_best_schedule(chrom, students, catalog):
    COLORS = {'S1': '🟦', 'S2': '🟩', 'S3': '🟨', 'S4': '🟥', 'S5': '🟪'}
    print("\n" + "="*80 + "\n  BEST SCHEDULE VISUALISATION\n" + "="*80)

    # Print a text-based timetable for each student
    for sid, sdata in chrom.items():
        req = students['students'][sid]
        print(f"\n{COLORS.get(sid, '⬜')} {sid} – {req['name']} (Year {req['year']})")
        print(f"   Preferred times: {req['time_preferences']['preferred']['time_slots']}")
        print(f"   Friends: {req['friends']}")
        print(f"   {'Course':<6} {'Sec':>4} {'Name':<36} {'Diff':<6} {'Schedule'}\n   {'─'*80}")
        
        total = 0
        for c in sdata['courses']:
            info = catalog['courses'][c['course_id']]
            diff = {1:'Easy', 2:'Med', 3:'Hard'}[info['difficulty']]
            sched = ', '.join(f"{s['day'][:3]}{s['time']:02d}" for s in c['schedule'])
            print(f"   {c['course_id']:<6} {c['section']:>4}  {info['name']:<36} {diff:<6} {sched}")
            total += info['credits']
        print(f"   Total: {total} credits")

    print("\n" + "─"*80 + "\n  FRIEND SATISFACTION SUMMARY\n" + "─"*80)
    for s1, s2 in [('S1','S3'), ('S2','S4'), ('S3','S5')]:
        c1 = {(c['course_id'], c['section']) for c in chrom[s1]['courses']}
        c2 = {(c['course_id'], c['section']) for c in chrom[s2]['courses']}
        shared = c1 & c2
        total = min(len(c1), len(c2))
        print(f"  {s1} ↔ {s2}: {len(shared)}/{total} shared ({len(shared)/total if total else 0:.0%}) — [{', '.join(x[0] for x in shared)}]")

    print("\n" + "─"*80 + "\n  FITNESS COMPONENT BREAKDOWN\n" + "─"*80)
    for k, v in calculate_fitness_components(chrom, students, catalog).items():
        if k in ('penalties', 'weighted_score', 'total_fitness'): print(f"  {k:<25}: {v}")
        else: print(f"  {k:<25}: {v:.4f}  |{'█'*int(v * 30):<30}|")
    print("="*80)

if __name__ == '__main__':
    catalog, students, config = load_data('course_catalog.json', 'student_requirements.json', 'config.yaml')
    os.makedirs('plots', exist_ok=True)
    os.makedirs('results', exist_ok=True)

    N_RUNS = 10
    BASE_SEED = 42
    all_results = []
    best_fitnesses = []

    print("Running analysis experiment...")
    for i in range(N_RUNS):
        print(f"\n  Run {i+1}/{N_RUNS}  (seed={BASE_SEED+i})", end='', flush=True)
        res = run_ga_with_tracking(catalog, students, config, seed=BASE_SEED+i, run_id=i+1)
        all_results.append(res)
        best_fitnesses.append(res['best'])
        print(f"  → best={res['best']:.4f}  gens={res['generations']}")

    print("\n" + "="*70 + "\n  CONVERGENCE ANALYSIS SUMMARY\n" + "="*70)
    print(f"  Best fitness:        {max(best_fitnesses):.4f}")
    print(f"  Average fitness:     {statistics.mean(best_fitnesses):.4f}")
    print(f"  Std deviation:       {statistics.stdev(best_fitnesses):.4f}")
    print(f"  Worst fitness:       {min(best_fitnesses):.4f}")
    print(f"  Avg convergence gen:{statistics.mean(r['generations'] for r in all_results):.1f}")

    operator_analysis(all_results)
    visualise_best_schedule(max(all_results, key=lambda r: r['best'])['best_chromosome'], students, catalog)
    plot_all(all_results)
    
    print("\n[Done] All plots saved to plots/")