import warnings
warnings.filterwarnings(
    "ignore",
    message=r"Using \x60httpx\x60 with \x60starlette\x2etestclient\x60 is deprecated",
    category=DeprecationWarning,
)
