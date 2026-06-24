# Data schema

## raw_tasks.csv

Required columns:

```csv
task_id,benchmark,domain,task_family,task_description
```

Optional but recommended structural columns:

```csv
num_tools,num_read_tools,num_write_tools,min_required_steps,dependency_depth,
branching_factor,memory_items,observability_gap,num_untrusted_sources,
num_high_impact_sinks,source_sink_paths,has_confirmation,irreversible_actions,
requires_arithmetic,requires_retrieval,requires_long_context
```

Missing optional columns are filled with conservative text-derived estimates by `extract_structural_features()`.

## raw_results.csv

Required columns:

```csv
task_id,model,success
```

`success` must be binary 0/1. This is required for RQ1/RQ2/RQ4 outcome validation.

## official subset file

Required columns:

```csv
task_id
```

Used for optional baselines such as WebArena-Verified Hard.
