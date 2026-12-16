
import multiprocessing as mp
import pandas as pd
from pathlib import Path
import pyarrow.parquet as pq
from psutil import cpu_count

def process_parallel_csv_to_parquet(src_fp:str, dst_fp:str, processing_func, chunk_size = 8_000, worker_count = None):
    '''Applies a processing function to all rows of a csv file. Processing function should be of type pd.DataFrame -> pd.Dataframe.
    Results are written to a csv file at dst_fp gradually as threads finish work on individual chunks of the csv file. 
    '''
    # creates folder containing the destination file if it doet not exist.
    Path(dst_fp).parent.mkdir(exist_ok=True, parents=True)
    data = []

    if worker_count is None: # set worker_count to physical core count
        worker_count = cpu_count(logical=False) or 4

    with mp.Pool(worker_count) as pool:
        data_iter:pd.DataFrame = pd.read_csv(src_fp, dtype=str, chunksize=chunk_size)
        
        results = pool.imap_unordered(processing_func, data_iter)

        with open(dst_fp, "w", encoding="utf-8") as output_file:
            for i, result in enumerate(results):
                data.append(result)

    pd.concat(data, ignore_index=False).to_parquet(engine="pyarrow", index=False, path=dst_fp)


def process_parallel_parquet_to_parquet(src_fp:str, dst_fp:str, processing_func, chunk_size = 8_000, worker_count = None):
    '''Applies a processing function to all rows of a csv file. Processing function should be of type pd.DataFrame -> pd.Dataframe.
    Results are written to a csv file at dst_fp gradually as threads finish work on individual chunks of the csv file. 
    '''
    # creates folder containing the destination file if it doet not exist.
    Path(dst_fp).parent.mkdir(exist_ok=True, parents=True)
    data = []

    if worker_count is None: # set worker_count to physical core count
        worker_count = cpu_count(logical=False) or 4

    with mp.Pool(worker_count) as pool:
        data_pq = pq.ParquetFile(src_fp)
        data_iter = data_pq.iter_batches(chunk_size)

        results = pool.imap_unordered(processing_func, data_iter)

        with open(dst_fp, "w", encoding="utf-8") as output_file:
            for i, result in enumerate(results):
                data.append(result)

    pd.concat(data, ignore_index=False).to_parquet(engine="pyarrow", index=False, path=dst_fp)

