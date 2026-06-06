from comfy_api.latest import ComfyExtension
from .nodes import SecureLoadImageURL


class SecureImageExtension(ComfyExtension):

    async def get_node_list(self):
        return [SecureLoadImageURL]


async def comfy_entrypoint():
    return SecureImageExtension()