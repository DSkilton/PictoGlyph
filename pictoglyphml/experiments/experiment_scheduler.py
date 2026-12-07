"""Choose jobs that fit the configured CPU and memory reservations."""

from pictoglyphml.experiments.experiment_registry import resources


class ResourceBudget:
    """Keep resource reservations separate from the persistent queue."""

    def __init__(self, workers, cpu_slots, memory_mib):
        if min(workers, cpu_slots, memory_mib) < 1:
            raise ValueError('Resource budgets must be positive')
        self.workers, self.cpu_slots, self.memory_mib = workers, cpu_slots, memory_mib

    def fits(self, kind, active):
        """Check estimated reservations for the candidate and active jobs."""
        estimates = [resources(name) for name in (*active, kind)]
        return len(estimates) <= self.workers and sum(x[0] for x in estimates) <= self.cpu_slots and sum(x[1] for x in estimates) <= self.memory_mib
