## Input File Contract

If a prompt names domain or problem paths, you must read the domain file and every listed problem file before proposing or responding with a candidate artifact or benchmark configuration. These files define the available predicates, actions, arities, object layout, initial facts, and goal literals; that context is required to form valid DL features, ground the module-program language, and propose a correct generalized module program or useful benchmark.

Read only the named domain/problem files. If a prompt names counterexample files, artifact files, or artifact roots, read only those named files or named artifact roots to understand the reported failure pattern. Read-only file inspection commands are allowed for these named paths; validation commands, MCP calls, helper scripts, and file edits are not allowed. Do not inspect parent directories, sibling repositories, run histories, benchmark corpora, held-out/test problems, or unrelated output directories.
