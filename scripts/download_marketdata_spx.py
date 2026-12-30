
from src.data.marketdata_options_downloader import (
    download_spx_options
)


if __name__ == "__main__":

    raw, validated, eligible = (
        download_spx_options()
    )
