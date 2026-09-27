"""Data preprocessing module implementing Phase 1 normalization standards."""
import re
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path
from tqdm import tqdm

_ALPHANUM_REGEX = re.compile(r'[^\w]+', re.UNICODE)


def normalize_text(text: str) -> str:
    """Strip whitespace and lowercase."""
    if text is None or pd.isna(text):
        return ""
    return str(text).strip().lower()


def compact_text(text: str) -> str:
    """Keep only Unicode alphanumeric characters and lowercase."""
    if text is None or pd.isna(text):
        return ""
    # Efficient unicode alphanumeric filtering
    return "".join(c for c in str(text).lower() if c.isalnum())


def process_tsv_to_parquet(
    tsv_path: Path,
    output_parquet_path: Path,
    chunksize: int = 500_000
) -> None:
    """Process a raw source TSV file into derived parquet format with standard columns."""
    output_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    
    print(f"Converting {tsv_path.name} to {output_parquet_path.name}...")
    
    for chunk in pd.read_csv(
        tsv_path,
        sep='\t',
        dtype={'entity_id': str, 'business_name': str, 'business_address': str, 'country': str},
        chunksize=chunksize,
        keep_default_na=False
    ):
        name_missing = chunk['business_name'].str.strip() == ''
        addr_missing = chunk['business_address'].str.strip() == ''
        
        name_norm = chunk['business_name'].str.strip().str.lower()
        addr_norm = chunk['business_address'].str.strip().str.lower()
        
        name_compact = chunk['business_name'].apply(compact_text)
        addr_compact = chunk['business_address'].apply(compact_text)
        
        df_out = pd.DataFrame({
            'entity_id': chunk['entity_id'],
            'business_name': chunk['business_name'],
            'business_address': chunk['business_address'],
            'country': chunk['country'],
            'business_name_norm': name_norm,
            'business_name_compact': name_compact,
            'business_name_is_missing': name_missing,
            'business_address_norm': addr_norm,
            'business_address_compact': addr_compact,
            'business_address_is_missing': addr_missing
        })
        
        table = pa.Table.from_pandas(df_out, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(output_parquet_path, table.schema, compression='snappy')
        writer.write_table(table)
        
    if writer:
        writer.close()
    print(f"Finished {output_parquet_path.name}")


def process_ground_truth(
    gt_tsv_path: Path,
    output_parquet_path: Path
) -> None:
    """
    Parse raw ground truth TSV into flattened pair format:
    source1_entity_id, matched_entity_id, matched_source ('S2' or 'S3')
    """
    output_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Parsing ground truth {gt_tsv_path.name}...")
    
    records = []
    chunksize = 200_000
    for chunk in pd.read_csv(
        gt_tsv_path,
        sep='\t',
        dtype={'source1_entity_id': str, 'matched_entity_ids': str},
        chunksize=chunksize,
        keep_default_na=False
    ):
        for _, row in chunk.iterrows():
            s1_id = row['source1_entity_id']
            matches = row['matched_entity_ids'].strip()
            if not matches:
                continue
            for m in matches.split(','):
                m = m.strip()
                if not m:
                    continue
                src = "S2" if m.startswith("S2-") else ("S3" if m.startswith("S3-") else "UNKNOWN")
                records.append({
                    'source1_entity_id': s1_id,
                    'matched_entity_id': m,
                    'matched_source': src
                })
                
    df_gt = pd.DataFrame(records)
    df_gt.to_parquet(output_parquet_path, index=False, compression='snappy')
    print(f"Saved {len(df_gt):,} ground truth pairs to {output_parquet_path.name}")
