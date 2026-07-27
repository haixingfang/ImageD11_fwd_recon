# gpu_utils.py, check gpu device property
# Haixing Fang, haixing.fang@esrf.fr
# Oct 15, 2024

try:
    import pycuda.driver as cuda
except ImportError:
    print(ImportError)

def gpu_check():
    """
    Check gpu device and cuda driver
    """
    try:
        #import pycuda.driver as cuda
        import pycuda.autoinit
        from pycuda.driver import Device as CudaDevice
        from pycuda.driver import device_attribute as dev_attrs

        __has_pycuda__ = True
    except ImportError:
        __has_pycuda__ = False
        CudaDevice = type(None)
    try:
        from pyopencl import Device as CLDevice

        __has_pyopencl__ = True
    except ImportError:
        CLDevice = type(None)
        __has_pyopencl__ = False
    print('__has_pycuda__: {}'.format(__has_pycuda__))
    print('__has_pyopencl__: {}'.format(__has_pyopencl__))
    return __has_pycuda__, __has_pyopencl__

def check_device_properties():
    """
    Check gpu device properties
    """
    __has_pycuda__, __has_pyopencl__ = gpu_check()
    if __has_pycuda__:
        device = cuda.Device(0)  # Assuming you're using device 0
        device_properties = device.get_attributes()
        
        free_memory, total_memory = cuda.mem_get_info()
        used_memory = total_memory - free_memory
        free_memory_gb = free_memory / (1024**3)
        used_memory_gb = used_memory / (1024**3)
        total_memory_gb = total_memory / (1024**3)

        max_threads_per_block = device_properties[cuda.device_attribute.MAX_THREADS_PER_BLOCK]
        max_block_dim_x = device_properties[cuda.device_attribute.MAX_BLOCK_DIM_X]
        max_block_dim_y = device_properties[cuda.device_attribute.MAX_BLOCK_DIM_Y]
        max_block_dim_z = device_properties[cuda.device_attribute.MAX_BLOCK_DIM_Z]

        max_grid_dim_x = device_properties[cuda.device_attribute.MAX_GRID_DIM_X]
        max_grid_dim_y = device_properties[cuda.device_attribute.MAX_GRID_DIM_Y]
        max_grid_dim_z = device_properties[cuda.device_attribute.MAX_GRID_DIM_Z]
        
        print('....... pycuda has been imported successfully .......')
        print("Total GPU Memory: {} GB".format(total_memory_gb))
        print("Used GPU Memory: {} GB".format(used_memory_gb))
        print("Free GPU Memory: {} GB".format(free_memory_gb))
        print("Maximum threads per block: {}".format(max_threads_per_block))
        print("Maximum block dimensions: {}, {}, {}".format(max_block_dim_x, max_block_dim_y, max_block_dim_z))
        print("Maximum grid dimensions: {}, {}, {}".format(max_grid_dim_x, max_grid_dim_y, max_grid_dim_z))
        return total_memory_gb
    else:
        print('Failed to load pycuda !')
        print('Trouble shooting:')
        print('1) you are not using a gpu machine;')
        print('2) you are using a gpu machine but you are not using a correct environment: probably you forgot to run module load jupyter-slurm !!!')
        return None

if __name__ == "__main__":
    check_device_properties()