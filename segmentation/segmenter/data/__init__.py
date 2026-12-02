"""Data handling utilities.

AzureDownloader (segmenter download) needs azure-storage-file-share, which the pipeline
itself does not: import it from segmenter.data.azure_downloader where it is used.
"""
