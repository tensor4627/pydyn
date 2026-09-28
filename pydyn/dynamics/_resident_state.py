"""Owned storage for the explicit device-mode state contract."""
import cupy as cp


class ResidentState:
    def __init__(self, state):
        self.state = state
        self.bindings = []
        self.import_count = 0
        self.closed = False
        self.extensions = tuple((name, id(ext)) for name,ext in state.iter_extensions())
        owners = [(state, ('r', 'p', 'm', 'box', 'atomic_number'))]
        owners += [(ext, tuple(k for k, a in vars(ext).items() if isinstance(a, cp.ndarray)))
                   for _, ext in state.iter_extensions()]
        # Allocate before publishing so allocation failure leaves State intact.
        for owner, names in owners:
            for name in names:
                value = getattr(owner, name)
                if type(value) is not cp.ndarray or not value.flags.c_contiguous:
                    raise ValueError('Resident state requires contiguous CuPy arrays')
                self.bindings.append((owner, name, value.copy()))
        self.species = state.atomic_number.copy()
        self.pbc = state.pbc.copy()
        for owner, name, owned in self.bindings:
            setattr(owner, name, owned)

    @property
    def buffer_bytes(self):
        return sum(a.nbytes for _, _, a in self.bindings) + self.species.nbytes + self.pbc.nbytes

    def rebind(self):
        if tuple((name,id(ext)) for name,ext in self.state.iter_extensions()) != self.extensions:
            raise RuntimeError("Device state extensions changed; call prepare() again")
        replacements = []
        for owner, name, owned in self.bindings:
            live = getattr(owner, name)
            if (type(live) is not cp.ndarray or live.shape != owned.shape
                    or live.dtype != owned.dtype or not live.flags.c_contiguous
                    or live.device.id != owned.device.id):
                raise RuntimeError('Device state layout changed; call prepare() again')
            if live is not owned:
                replacements.append((owner, name, owned, live))
        if (not bool(cp.array_equal(self.state.atomic_number, self.species))
                or not bool(cp.array_equal(cp.asarray(self.state.pbc), cp.asarray(self.pbc)))):
            raise RuntimeError('Device species/PBC changed; call prepare() again')
        # Copy through independent temporaries if multiple replacement arrays
        # overlap resident storage. Boundary imports must be simultaneous.
        copies = [(o, n, a, b.copy()) for o, n, a, b in replacements]
        for owner, name, owned, value in copies:
            cp.copyto(owned, value)
            setattr(owner, name, owned)
        self.import_count += len(copies)

    def close(self):
        if self.closed:
            return
        cp.cuda.get_current_stream().synchronize()
        detached = [(o, n, getattr(o, n).copy()) for o, n, a in self.bindings]
        for owner, name, value in detached:
            setattr(owner, name, value)
        self.closed = True
