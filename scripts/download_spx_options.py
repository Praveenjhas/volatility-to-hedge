
from src.data.options_downloader import (
    download_options_chain
)


if __name__ == "__main__":

    raw, clean, metadata = download_options_chain()
