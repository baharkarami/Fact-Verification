#!/usr/bin/env python3
"""
Download assets for ProoFVer system
Downloads FEVER dataset, manual annotations, and external knowledge resources
"""

import os
import json
import requests
import nltk
from pathlib import Path
from tqdm import tqdm
import zipfile
import tarfile
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class AssetDownloader:
    def __init__(self, base_dir=".."):
        self.base_dir = Path(base_dir)
        self.data_dir = self.base_dir / "data"
        self.data_dir.mkdir(exist_ok=True)
        
        # FEVER dataset URLs
        self.fever_urls = {
            "train": "https://s3-eu-west-1.amazonaws.com/fever.public/train.jsonl",
            "dev": "https://s3-eu-west-1.amazonaws.com/fever.public/dev.jsonl",
            "test": "https://s3-eu-west-1.amazonaws.com/fever.public/test.jsonl"
        }
        
        # Manual annotation logs URL (Thorne and Vlachos 2021b)
        self.annotation_url = "https://github.com/UKPLab/fever-2018-team-athene/raw/master/data/fever-data/annotation_logs.jsonl"
        
        # PPDB 2.0 URL
        self.ppdb_url = "https://www.cis.upenn.edu/~ccb/ppdb/releases/2.0/ppdb-2.0-xxxl-lexical.extended.synonyms.uniquepairs.gz"
        
    def download_file(self, url, filepath, description):
        """Download a file with progress bar"""
        try:
            response = requests.get(url, stream=True)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            
            with open(filepath, 'wb') as file, tqdm(
                desc=description,
                total=total_size,
                unit='B',
                unit_scale=True,
                unit_divisor=1024,
            ) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        file.write(chunk)
                        pbar.update(len(chunk))
            
            logger.info(f"Successfully downloaded {description}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to download {description}: {str(e)}")
            return False
    
    def download_fever_dataset(self):
        """Download FEVER dataset splits"""
        logger.info("Starting FEVER dataset download...")
        
        for split_name, url in self.fever_urls.items():
            filepath = self.data_dir / f"{split_name}.jsonl"
            
            if filepath.exists():
                logger.info(f"{split_name}.jsonl already exists, skipping...")
                continue
                
            logger.info(f"Downloading {split_name} split...")
            success = self.download_file(url, filepath, f"FEVER {split_name} split")
            
            if success:
                # Verify the file is valid JSONL
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        first_line = f.readline().strip()
                        json.loads(first_line)
                    logger.info(f"Verified {split_name}.jsonl format")
                except Exception as e:
                    logger.error(f"Invalid JSONL format in {split_name}.jsonl: {str(e)}")
                    filepath.unlink()  # Remove invalid file
                    return False
        
        logger.info("FEVER dataset download completed successfully")
        return True
    
    def download_manual_annotations(self):
        """Download manual annotation logs"""
        logger.info("Starting manual annotation logs download...")
        
        filepath = self.data_dir / "annotation_logs.jsonl"
        
        if filepath.exists():
            logger.info("Manual annotation logs already exist, skipping...")
            return True
        
        success = self.download_file(
            self.annotation_url, 
            filepath, 
            "Manual annotation logs"
        )
        
        if success:
            # Verify the file
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    first_line = f.readline().strip()
                    json.loads(first_line)
                logger.info("Verified annotation logs format")
            except Exception as e:
                logger.error(f"Invalid format in annotation logs: {str(e)}")
                filepath.unlink()
                return False
        
        return success
    
    def download_ppdb(self):
        """Download Paraphrase Database (PPDB 2.0)"""
        logger.info("Starting PPDB download...")
        
        ppdb_dir = self.data_dir / "ppdb"
        ppdb_dir.mkdir(exist_ok=True)
        
        filepath = ppdb_dir / "ppdb-2.0-xxxl-lexical.extended.synonyms.uniquepairs.gz"
        
        if filepath.exists():
            logger.info("PPDB already exists, skipping...")
            return True
        
        success = self.download_file(
            self.ppdb_url,
            filepath,
            "PPDB 2.0 database"
        )
        
        if success:
            logger.info("PPDB download completed successfully")
        
        return success
    
    def download_nltk_resources(self):
        """Download NLTK resources including WordNet"""
        logger.info("Downloading NLTK resources...")
        
        try:
            nltk.download('wordnet', quiet=True)
            nltk.download('punkt', quiet=True)
            nltk.download('averaged_perceptron_tagger', quiet=True)
            nltk.download('maxent_ne_chunker', quiet=True)
            nltk.download('words', quiet=True)
            logger.info("NLTK resources downloaded successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to download NLTK resources: {str(e)}")
            return False
    
    def create_data_info(self):
        """Create a data info file documenting downloaded assets"""
        info_file = self.data_dir / "data_info.json"
        
        info = {
            "fever_dataset": {
                "description": "FEVER dataset splits (train, dev, test)",
                "files": [f for f in self.data_dir.glob("*.jsonl")],
                "source": "FEVER dataset homepage"
            },
            "manual_annotations": {
                "description": "Manual annotation logs from Thorne and Vlachos (2021b)",
                "files": ["annotation_logs.jsonl"],
                "source": "https://github.com/UKPLAB/fever-2018-team-athene"
            },
            "ppdb": {
                "description": "Paraphrase Database 2.0",
                "files": [f for f in (self.data_dir / "ppdb").glob("*")],
                "source": "https://www.cis.upenn.edu/~ccb/ppdb/"
            },
            "nltk_resources": {
                "description": "NLTK resources including WordNet",
                "resources": ["wordnet", "punkt", "averaged_perceptron_tagger", "maxent_ne_chunker", "words"]
            }
        }
        
        with open(info_file, 'w', encoding='utf-8') as f:
            json.dump(info, f, indent=2, default=str)
        
        logger.info("Data info file created successfully")
    
    def run_all_downloads(self):
        """Run all download operations"""
        logger.info("Starting ProoFVer asset download process...")
        
        # Create necessary directories
        (self.data_dir / "ppdb").mkdir(exist_ok=True)
        
        # Download all assets
        success = True
        
        success &= self.download_fever_dataset()
        success &= self.download_manual_annotations()
        success &= self.download_ppdb()
        success &= self.download_nltk_resources()
        
        if success:
            self.create_data_info()
            logger.info("All assets downloaded successfully!")
            logger.info(f"Assets saved to: {self.data_dir.absolute()}")
        else:
            logger.error("Some downloads failed. Check the logs above for details.")
        
        return success

def main():
    """Main function"""
    downloader = AssetDownloader()
    success = downloader.run_all_downloads()
    
    if success:
        print("\nProoFVer assets download completed successfully!")
        print(f"Data directory: {downloader.data_dir.absolute()}")
    else:
        print("\nSome downloads failed. Check the logs above for details.")
        exit(1)

if __name__ == "__main__":
    main()