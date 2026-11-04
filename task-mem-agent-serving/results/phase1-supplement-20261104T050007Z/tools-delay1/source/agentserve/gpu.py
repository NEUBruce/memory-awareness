"""Read memory for a visible MIG device when physical GPU counters are denied."""
import ctypes as ct
import subprocess


class _Memory(ct.Structure):
    _fields_ = [('total', ct.c_ulonglong), ('free', ct.c_ulonglong), ('used', ct.c_ulonglong)]


def gpu_sample():
    query = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,memory.total,utilization.gpu',
                            '--format=csv,noheader,nounits'], capture_output=True, text=True)
    result = {'gpu_csv': query.stdout.strip(), 'gpu_returncode': query.returncode,
              'gpu_scope': 'physical'}
    if query.returncode == 0 and query.stdout and 'Insufficient' not in query.stdout and 'N/A' not in query.stdout:
        return result
    try:
        lib = ct.CDLL('libnvidia-ml.so.1')
        if lib.nvmlInit_v2() != 0:
            return result
        try:
            physical = ct.c_void_p()
            if lib.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(physical)) != 0:
                return result
            # This experiment is restricted to one visible GPU/MIG allocation.
            for index in range(32):
                handle = ct.c_void_p()
                if lib.nvmlDeviceGetMigDeviceHandleByIndex(physical, index, ct.byref(handle)) != 0:
                    continue
                mem = _Memory()
                if lib.nvmlDeviceGetMemoryInfo(handle, ct.byref(mem)) == 0:
                    return dict(result, gpu_csv=f'0, {mem.used/2**20}, {mem.total/2**20}, N/A',
                                gpu_scope='mig', gpu_mig_index=index,
                                gpu_utilization_available=False)
        finally:
            lib.nvmlShutdown()
    except (OSError, AttributeError):
        pass
    return result
