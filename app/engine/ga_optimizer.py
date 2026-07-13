"""
Genetic Algorithm Optimizer with Roulette-Wheel Selection.

Searches for optimal cosmetic formulations by evolving a population
of recipe vectors, using the ML surrogate model for rapid fitness evaluation.
"""
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field

from app.engine.feature_engineering import FeatureEngineer
from app.engine.predictor import Predictor
from app.engine.fitness import evaluate_fitness_vector


@dataclass
class GAConfig:
    pop_size: int = 200
    n_generations: int = 100
    crossover_rate: float = 0.8
    mutation_rate: float = 0.1
    elite_size: int = 5
    early_stop_gen: int = 20
    early_stop_threshold: float = 0.01


@dataclass
class GAResult:
    best_individual: np.ndarray
    best_fitness: float
    best_concentrations: Dict[str, float]
    best_process: Dict[str, float]
    best_predictions: List[float]
    history: List[Dict] = field(default_factory=list)


class GAOptimizer:
    """Genetic algorithm for cosmetic formulation optimization."""

    def __init__(self, featurizer: FeatureEngineer, predictor: Predictor):
        self.fe = featurizer
        self.predictor = predictor
        self.n_ingredients = featurizer.n_concentration_features
        self.n_process = featurizer.n_process_features
        self.n_genes = self.n_ingredients + self.n_process

    # ── bounds ──────────────────────────────────────────────────────
    def _all_bounds(self) -> np.ndarray:
        """(n_genes, 2) array of [low, high]."""
        ing_b = np.array(self.fe.ingredient_bounds())  # (n_ingredients, 2)
        proc_b = np.array(self.fe.process_bounds())     # (n_process, 2)
        return np.vstack([ing_b, proc_b])

    # ── normalisation ───────────────────────────────────────────────
    @staticmethod
    def _normalize_concentrations(individual: np.ndarray, n_ing: int) -> np.ndarray:
        """Scale the concentration portion to sum to 1.0."""
        conc = individual[:n_ing].copy()
        total = conc.sum()
        if total > 1e-8:
            individual[:n_ing] = conc / total
        return individual

    # ── population init ─────────────────────────────────────────────
    def initialize(self, bounds: np.ndarray, known: Optional[List[np.ndarray]] = None) -> np.ndarray:
        """Random + seeded population."""
        n = self.n_genes
        pop = []
        n_random = self.config.pop_size - (len(known) if known else 0)

        for _ in range(max(n_random, 0)):
            ind = np.zeros(n)
            for j, (lo, hi) in enumerate(bounds):
                ind[j] = np.random.uniform(lo, hi)
            ind = self._normalize_concentrations(ind, self.n_ingredients)
            pop.append(ind)

        if known:
            for k in known[:self.config.pop_size]:
                pop.append(k[:n].copy())

        return np.array(pop[:self.config.pop_size])

    # ── roulette wheel selection ────────────────────────────────────
    @staticmethod
    def roulette_select(population: np.ndarray, fitness: np.ndarray, n_select: int) -> np.ndarray:
        """Fitness-proportionate selection."""
        f = fitness.copy()
        f_min = f.min()
        if f_min < 0:
            f = f - f_min + 1e-8
        total = f.sum()
        if total < 1e-12:
            probs = np.ones(len(f)) / len(f)
        else:
            probs = f / total
        cum = np.cumsum(probs)
        idx = np.searchsorted(cum, np.random.random(n_select))
        return population[idx]

    # ── SBX crossover ───────────────────────────────────────────────
    @staticmethod
    def sbx_crossover(p1: np.ndarray, p2: np.ndarray, rate: float = 0.8, eta: float = 10.0,
                      bounds: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        c1, c2 = p1.copy(), p2.copy()
        if np.random.random() > rate:
            return c1, c2
        for i in range(len(p1)):
            if np.random.random() < 0.5:
                u = np.random.random()
                if u <= 0.5:
                    beta = (2 * u) ** (1 / (eta + 1))
                else:
                    beta = (1 / (2 * (1 - u))) ** (1 / (eta + 1))
                c1[i] = 0.5 * ((1 + beta) * p1[i] + (1 - beta) * p2[i])
                c2[i] = 0.5 * ((1 - beta) * p1[i] + (1 + beta) * p2[i])
                if bounds is not None:
                    c1[i] = np.clip(c1[i], bounds[i, 0], bounds[i, 1])
                    c2[i] = np.clip(c2[i], bounds[i, 0], bounds[i, 1])
        return c1, c2

    # ── gaussian mutation ───────────────────────────────────────────
    @staticmethod
    def gaussian_mutate(ind: np.ndarray, bounds: np.ndarray, rate: float = 0.1,
                        strength: float = 0.05) -> np.ndarray:
        m = ind.copy()
        for i in range(len(ind)):
            if np.random.random() < rate:
                sigma = strength * (bounds[i, 1] - bounds[i, 0])
                m[i] += np.random.normal(0, sigma)
                m[i] = np.clip(m[i], bounds[i, 0], bounds[i, 1])
        return m

    # ── target index resolution ─────────────────────────────────────
    def _resolve_target_indices(self, target_specs: List[Dict]) -> List[int]:
        """Map target_spec names to predictor output column indices."""
        pred_names = self.predictor.target_names
        indices = []
        for spec in target_specs:
            name = spec.get("name", "")
            if name in pred_names:
                indices.append(pred_names.index(name))
            else:
                raise ValueError(f"Target '{name}' not in model outputs: {pred_names}")
        return indices

    # ── fitness evaluation ──────────────────────────────────────────
    def _evaluate(self, population: np.ndarray,
                  target_specs: List[Dict],
                  weights: List[float]) -> np.ndarray:
        """Transform GA individuals (conc + process) into full feature vectors."""
        proc_keys = ["temp_water", "temp_oil", "homo_speed", "homo_time",
                      "cool_rate", "ph_target", "aging_hours"]
        n = len(population)
        X_full = np.zeros((n, self.fe.n_features_total), dtype=np.float32)

        for i in range(n):
            conc_vec = population[i, :self.n_ingredients]
            proc_vec = population[i, self.n_ingredients:]
            concentrations = self.fe.decode_concentrations(conc_vec)
            concentrations = {k: v for k, v in concentrations.items() if v > 0.001}
            if not concentrations:
                concentrations = {"去离子水": 100.0}
            process = {k: float(proc_vec[j]) for j, k in enumerate(proc_keys)}
            X_full[i] = self.fe.transform(concentrations, process)

        Y_all = self.predictor.predict(X_full)
        # select only requested target columns
        idx = self._resolve_target_indices(target_specs)
        Y = Y_all[:, idx]
        return evaluate_fitness_vector(Y, target_specs, weights)

    # ── convergence check ───────────────────────────────────────────
    @staticmethod
    def _has_converged(history: List[float], n: int, threshold: float) -> bool:
        if len(history) < n:
            return False
        recent = history[-n:]
        return (max(recent) - min(recent)) < threshold

    # ── main loop ───────────────────────────────────────────────────
    def run(self, target_specs: List[Dict], weights: List[float],
            config: Optional[GAConfig] = None,
            known_recipes: Optional[List[np.ndarray]] = None) -> GAResult:
        """Execute the full genetic algorithm.

        Args:
            target_specs: list of target specifications per output.
            weights: importance weights per output.
            config: GA hyperparameters.
            known_recipes: pre-encoded recipe vectors to seed population.

        Returns:
            GAResult with best formulation and convergence history.
        """
        self.config = config or GAConfig()
        cfg = self.config
        bounds = self._all_bounds()

        # init
        pop = self.initialize(bounds, known_recipes)
        fitness_history = []

        for gen in range(cfg.n_generations):
            # evaluate
            fit = self._evaluate(pop, target_specs, weights)

            best_idx = np.argmax(fit)
            fitness_history.append(float(fit[best_idx]))

            # elite
            elite_idx = np.argsort(fit)[-cfg.elite_size:]
            elite = pop[elite_idx].copy()

            # select parents
            parents = self.roulette_select(pop, fit, cfg.pop_size - cfg.elite_size)

            # crossover + mutate
            offspring = []
            for i in range(0, len(parents), 2):
                p1 = parents[i]
                p2 = parents[min(i + 1, len(parents) - 1)]
                c1, c2 = self.sbx_crossover(p1, p2, cfg.crossover_rate, bounds=bounds)
                c1 = self.gaussian_mutate(c1, bounds, cfg.mutation_rate)
                c2 = self.gaussian_mutate(c2, bounds, cfg.mutation_rate)
                c1 = self._normalize_concentrations(c1, self.n_ingredients)
                c2 = self._normalize_concentrations(c2, self.n_ingredients)
                offspring.extend([c1, c2])

            # next generation
            pop = np.vstack([elite, np.array(offspring[:cfg.pop_size - cfg.elite_size])])

            # early stop
            if self._has_converged(fitness_history, cfg.early_stop_gen, cfg.early_stop_threshold):
                break

        # final evaluation
        final_fit = self._evaluate(pop, target_specs, weights)
        best_idx = np.argmax(final_fit)
        best_vec = pop[best_idx]

        # decode
        conc_vec = best_vec[:self.n_ingredients]
        proc_vec = best_vec[self.n_ingredients:]

        best_conc = self.fe.decode_concentrations(conc_vec)
        proc_keys = ["temp_water", "temp_oil", "homo_speed", "homo_time",
                      "cool_rate", "ph_target", "aging_hours"]
        best_proc = {k: round(float(proc_vec[i]), 2) for i, k in enumerate(proc_keys)}

        X_best = self.fe.transform(best_conc, best_proc).reshape(1, -1)
        predictions = self.predictor.predict(X_best)[0]

        return GAResult(
            best_individual=best_vec,
            best_fitness=float(final_fit[best_idx]),
            best_concentrations=best_conc,
            best_process=best_proc,
            best_predictions=predictions.tolist(),
            history=[{"generation": i, "best_fitness": f}
                      for i, f in enumerate(fitness_history)],
        )
