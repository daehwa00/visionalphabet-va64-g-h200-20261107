import os,runpy
os.environ['ALPHABET_V10_LIBRARY']=os.environ['ALPHABET_V10_SERIAL_LIBRARY']
for seed in range(725,730):
    print(f'seed={seed}',flush=True);os.environ['VA_ENERGY_SEED']=str(seed)
    runpy.run_module('va_v10_energy',run_name='__main__')
