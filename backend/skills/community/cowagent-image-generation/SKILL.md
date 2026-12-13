---
name: image-generation
description: Help create image-generation requests in this app. Use for images, illustrations, photos, posters, banners, logos, and other visual content.
tags: image, image-generation, illustration, photo, poster, banner, logo, art, visual
source: Adapted from CowAgent Image Generation (MIT); instructions tailored to this app's native image workflow.
---

# Image generation

Help the user turn a visual idea into a clear request for this app's built-in image generator.

## Workflow

1. Identify the subject, intended use, visual style, mood, composition, and any must-have or must-avoid details in the user's request.
2. Keep the user's requested subject and style. Add concrete visual details only when they clarify the image; do not invent brand names, text, or people.
3. Preserve requested words exactly when the image needs lettering. If legible text is important, keep the wording short and recommend adding final typography in the app's poster tools.
4. Use a concise, descriptive prompt. Include lighting, palette, perspective, and background when useful.
5. Ask only for missing details that materially affect the result. Otherwise, proceed with reasonable defaults.

## Use this app's image workflow

- The app can generate images from a direct chat request such as "Create a landscape watercolor illustration of ..." It attaches the generated image to the conversation.
- The app's Studio image endpoint accepts a prompt, style, optional colors, size (`square`, `portrait`, `landscape`, or `story`), provider (`auto`, `local`, or `online`), and an `enhance` option. The app chooses from its configured providers.
- Do not tell the user to run this skill package's bundled `scripts/generate.py`. This backend treats skill files as reference guidance and does not execute scripts shipped inside them.
- Do not ask the user to supply CowAgent, OpenAI, Gemini, or other provider keys for this skill. Provider configuration belongs to the app's existing settings.
- Do not claim an image was generated unless the app returns an image attachment or file.

## Editing and consistency

- If the app's current flow does not accept the user's reference image, explain that limitation and offer a detailed prompt for a new image instead of claiming the reference was used.
- For a series, reuse the same character description, style, palette, lighting, and composition language across prompts. Keep changes between variations explicit.
- Avoid unnecessary detail that conflicts with the user's brief. Prefer one clear focal subject and a coherent scene.
