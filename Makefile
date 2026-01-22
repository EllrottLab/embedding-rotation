
NOTEBOOKS = $(shell find ./notebooks/ ./figures/ ./prep/ -name .ipynb_checkpoints -prune -o -type f -name "*.ipynb" -print)

default:
	@echo Testing

build:
	nextflow build_models.nf --outdir ./models/

analysis:
	@echo Running analysis...
	@for notebook in $(NOTEBOOKS); do \
		markdown=$${notebook%.ipynb}.md; \
		if [ ! -f $$markdown ]; then \
			jupyter nbconvert --to markdown --execute $$notebook; \
		else \
			echo "$$markdown already exists, skipping..."; \
		fi; \
	done

build-manifest:
	find ./data/ -type f -exec shasum -a 256  {} \; > Manifest

clean-notebooks: $(NOTEBOOKS)
	@echo "--- Clearing outputs using jupyter nbconvert ---"
	for nb in $(NOTEBOOKS); do \
			echo "Cleaning $$nb..."; \
			jupyter nbconvert --clear-output --inplace "$$nb"; \
	done
	@echo "--- Finished clearing outputs ---"