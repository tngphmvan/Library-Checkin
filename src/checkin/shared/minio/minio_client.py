import logging
from configparser import ConfigParser
from minio import Minio
from minio.error import S3Error
from pydantic import BaseModel
import urllib3
import sys
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
import os

# Load environment variables from .env file
load_dotenv()

LOGGER = logging.getLogger("minio_client")

class MinIOInput(BaseModel):
    bucket_name: str
    object_name: str
    file_path: str = None

class MinioClient:
    def __init__(self):
        http_client = urllib3.PoolManager(cert_reqs='NONE', maxsize=10)
        self.minio_client = Minio(
            os.getenv("MINIO__LOCAL_HOST"), 
            access_key=os.getenv("FRONTEND_USERNAME"),  
            secret_key=os.getenv("FRONTEND_PASSWORD"), 
            secure=os.getenv("MINIO_SSL") == "True",
            http_client=http_client
        )
        if os.getenv("MINIO_DEBUG", "True") == "True":
            self.minio_client.trace_on(sys.stderr)
        self.executor = ThreadPoolExecutor(max_workers=4)
    def list_buckets(self):
        try:
            return self.minio_client.list_buckets()
        except S3Error as e:  
            LOGGER.error(f"List buckets failed: {e}")
            return None

    def list_objects(self, bucket_name, directory=None):
        try:
            return self.minio_client.list_objects(bucket_name, prefix=directory, recursive=False)
        except S3Error as e:  
            LOGGER.error(f"List objects failed: {e}")
            return None

    def get_object(self, input_data: MinIOInput):
        if not input_data.file_path:
            raise ValueError("file_path required")
        return self.executor.submit(
            self.minio_client.fget_object, input_data.bucket_name, input_data.object_name, input_data.file_path
        )

    def put_object(self, input_data: MinIOInput):
        if not input_data.file_path:
            raise ValueError("file_path required")
        return self.executor.submit(
            self.minio_client.fput_object, input_data.bucket_name, input_data.object_name, input_data.file_path
        )

    def delete_object(self, input_data: MinIOInput):
        try:
            self.minio_client.remove_object(input_data.bucket_name, input_data.object_name)
            LOGGER.info(f"Deleted object {input_data.object_name} from bucket {input_data.bucket_name}")
        except S3Error as e:
            LOGGER.error(f"Failed to delete object {input_data.object_name}: {e}")
            raise  
