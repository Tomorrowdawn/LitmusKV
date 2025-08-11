install:
	cd csrc && make
	uv pip install -e .
