"""Private grouped DLPack handoff preserving Torch storage and CUDA ordering."""
import cupy as cp
import torch
import torch.utils.dlpack as torch_dlpack


def grouped_outputs(values):
    """Share supported tensors after one producer-to-consumer stream dependency.

    Return None for the existing generic conversion path. Each consumed capsule
    retains its own Torch allocation; no raw-pointer lifetime is introduced.
    """
    if not values:
        return None
    first=values[0]
    if type(first) is not torch.Tensor or first.device.type!='cuda':
        return None
    device=first.device
    if (device.index!=cp.cuda.runtime.getDevice()
            or device.index!=torch.cuda.current_device()
            or any(type(v) is not torch.Tensor or v.device!=device
                   or v.dtype!=torch.float64 or v.layout!=torch.strided
                   or not v.is_contiguous() or v.is_conj() or v.is_neg()
                   for v in values)):
        return None
    producer=torch.cuda.current_stream(device)
    consumer=cp.cuda.get_current_stream()
    if producer.cuda_stream!=consumer.ptr:
        event=torch.cuda.Event()
        event.record(producer)
        torch.cuda.ExternalStream(consumer.ptr,device=device).wait_event(event)
    # Capsules do not negotiate streams: the single dependency above covers
    # every already-produced tensor, including the freshly reordered virial.
    return tuple(cp.from_dlpack(torch_dlpack.to_dlpack(v.detach())) for v in values)
