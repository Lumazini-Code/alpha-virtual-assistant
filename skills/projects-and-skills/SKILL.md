---
name: projects-and-skills
description: Use when the user asks to save a procedure as a reusable skill ("transforma isso em skill", "save these steps for next time"), or asks which skills exist.
---

# Creating durable things

## Skills

- `skill_create(...)` saves a reusable playbook (SKILL.md), selectable from the NEXT user request.
- The `description` is what the semantic selector matches on: state WHAT the skill does and WHEN to use it. A vague description means the skill will never be selected.
- Call `skill_list` first to avoid duplicating an installed skill.
- Not for facts (use memory) and not for one-off instructions.

`skill_list` shows what exists; use it when the user asks which skills you have.
