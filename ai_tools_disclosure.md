# AI Tools Disclosure

## Tools Used

### Claude (Anthropic)
- **Purpose**: Project planning, architecture design, code review
- **Usage**: Used for brainstorming the two-stage vision pipeline approach, structuring the project, and reviewing code logic for correctness
- **Model**: Claude Opus 4.6

### Antigravity IDE (Google DeepMind)
- **Purpose**: Code generation, debugging, project scaffolding
- **Usage**: Used for writing boilerplate code, implementing components, and setting up the build toolchain
- **Agent**: Antigravity coding assistant

## Disclosure Statement

All AI-generated code was thoroughly reviewed, understood, and tested by the team. The AI tools were used as productivity aids — the architectural decisions, algorithm choices (CLAHE preprocessing, DBSCAN clustering, YOLOv8 training), and design system were conceived and directed by the team.

The YOLOv8 model was trained locally on team hardware (Apple M4 Pro) using a publicly available dataset from Roboflow Universe (CC BY 4.0 license). No cloud inference APIs were used in the final application — all processing runs offline.

## What Was Human-Directed

- Problem identification and solution design
- Dataset selection and training hyperparameter tuning
- UI/UX design system and accessibility requirements
- Computer vision pipeline architecture (preprocessing → detection → clustering → decoding)
- All testing and validation
- Final code review and approval of every file
