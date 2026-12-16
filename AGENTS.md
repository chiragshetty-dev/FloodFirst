# FloodFirst Development Rules (`AGENTS.md`)

This document defines the mandatory engineering rules and backup policy for the **FloodFirst** project.

## Development Instructions

1. **Primary Language**: Use Python as the primary programming language.
2. **Numerical Calculations**: Use NumPy for numerical calculations and array operations.
3. **Graphical Simulation**: Use Pygame for the graphical simulation.
4. **Graphs & Visualization**: Use Matplotlib for graphs and experiment visualization.
5. **Automated Testing**: Use `pytest` for automated testing.
6. **Separation of Concerns**: Keep simulation logic independent from graphical rendering.
7. **Modularity**: Use modular Python files instead of putting everything into one large file.
8. **Truth vs. Belief Separation**: Keep actual hidden occupancy information separate from the planner's estimated probabilities.
9. **No Truth Leakage**: The planner must never access hidden simulation truth.
10. **Reproducibility**: Use reproducible random seeds for all experiments.
11. **Code Clarity**: Use meaningful variable names, functions, classes, and comments.
12. **Simplicity**: Avoid unnecessary frameworks and complicated abstractions.
13. **No Machine Learning**: Do not introduce machine learning unless explicitly requested later.
14. **Single-Drone First**: Build a single-drone system first.
15. **Simulation Only**: Do not integrate real drone hardware, PX4, or Gazebo.
16. **No Git/GitHub**: Do not connect Git or GitHub.
17. **No External Clones**: Do not clone any external repository.
18. **Inspect Before Overwriting**: Do not overwrite existing project files without inspecting them first.
19. **Explain Before Modifying**: Before major modifications, explain which files you intend to create or modify.
20. **Test After Every Stage**: After every implementation stage, run tests and fix errors before proceeding.
21. **Verify Claims**: Never claim that something works unless you have actually executed and verified it.

## Backup Policy

Since this project is not using Git, a `backups/` folder is maintained in the project root.

Before each major implementation phase:
- Create a separate backup of the current working project inside `backups/`.
- Use a descriptive folder name (for example, `backups/phase_01_before_world`).
- Never overwrite an earlier backup.
- Verify that the backup was actually created before starting the phase.
