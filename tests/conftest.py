def pytest_addoption(parser):
    parser.addoption(
        "--record",
        action="store_true",
        help="With -m live: save raw provider responses to tests/fixtures/",
    )
