
NOTEBOOKS = $(shell find ./notebooks/ -name .ipynb_checkpoints -prune -o -type f -name "*.ipynb" -print)

default:
	@echo Testing

build-manifest:
	find ./data/ -type f -exec shasum -a 256  {} \; > Manifest

clean-notebooks: $(NOTEBOOKS)
	@echo "--- Clearing outputs using jupyter nbconvert ---"
	for nb in $(NOTEBOOKS); do \
			echo "Cleaning $$nb..."; \
			jupyter nbconvert --clear-output --inplace "$$nb"; \
	done
	@echo "--- Finished clearing outputs ---"