"""One loaded FLUX 3 Image Klein that serves both txt2img and editing.

mflux splits them into two classes that share all weights and differ only in
`generate_image`. Imports mflux at module level: only load it in the image env.
"""
from __future__ import annotations

from mflux.models.flux3.variants.edit.flux3_klein_edit import Flux3KleinEdit
from mflux.models.flux3.variants.txt2img.flux3_klein import Flux3Klein

# mflux caches every prompt's embeddings for the model's lifetime, which grows
# without bound in a server.
_PROMPT_CACHE_LIMIT = 16


class Flux3KleinUnified(Flux3KleinEdit, Flux3Klein):
    def generate_image(self, seed, prompt, image_paths=None, num_inference_steps=None,
                       width=None, height=None, guidance=None):
        if guidance is not None and not self.model_config.supports_guidance:
            # mflux would silently drop it.
            raise ValueError("guidance_scale is only supported by FLUX 3 Image Klein Base, not the distilled model")
        if len(self.prompt_cache) > _PROMPT_CACHE_LIMIT:
            self.prompt_cache.clear()
        kwargs = dict(seed=seed, prompt=prompt, num_inference_steps=num_inference_steps, guidance=guidance)
        if image_paths:
            # No size: mflux renders on the first reference's canvas.
            return Flux3KleinEdit.generate_image(
                self, image_paths=image_paths, width=width, height=height, **kwargs)
        return Flux3Klein.generate_image(self, width=width or 1024, height=height or 1024, **kwargs)
