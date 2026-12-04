"""Optional MD lifecycle hooks with stateless defaults and explicit ownership."""


class SimulationHook:
    """Inherit only the callbacks a component needs; legacy duck hooks also work.

    Force queries may be speculative. after_step runs at the completed MD
    boundary, before observers, and is the place to commit a component's history.
    """
    def force_evaluators(self):
        return ()

    def validate(self, sim):
        pass

    def on_initialize(self, sim):
        pass

    def before_step(self, sim):
        pass

    def geometry_changed(self, state, context, fields):
        pass

    def after_step(self, sim):
        pass

    def on_error(self, sim, error):
        pass

    def on_finalize(self, sim):
        pass
