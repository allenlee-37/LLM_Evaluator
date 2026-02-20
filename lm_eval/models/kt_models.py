import os
from functools import cached_property
from typing import Any, Dict, List, Optional, Tuple, Union

from lm_eval.api.registry import register_model
from lm_eval.models.api_models import TemplateAPI
from lm_eval.models.utils import handle_stop_sequences
from lm_eval.utils import eval_logger
from lm_eval.models.openai_completions import LocalChatCompletion

from dotenv import load_dotenv
load_dotenv()

@register_model("azure-endpoint-1")
class MidmChatCompletion(LocalChatCompletion):
    def __init__(
        self,
        base_url=None,
        tokenizer_backend=None,
        tokenized_requests=False,
        **kwargs,
    ):
        url_paths = {
            "midm-bitext-base-chat": "https://endpt-midm-1-external.koreacentral.inference.ml.azure.com/v1/chat/completions",
            "midm-bitext-mini-chat": "https://adb-4351746746502443.3.azuredatabricks.net/driver-proxy-api/o/0/0307-040230-maj72iq5/8267/v1/chat/completions",
            "midm-bitext-base-chat-c04": "https://adb-4351746746502443.3.azuredatabricks.net/driver-proxy-api/o/0/0310-073600-gcuymq15/8267/v1/chat/completions",
            "midm-bitext-base-chat-c08": "https://adb-4351746746502443.3.azuredatabricks.net/driver-proxy-api/o/0/0310-073759-vpms0hr/8267/v1/chat/completions",
            "Phi-4-mini-instruct": "https://adb-4351746746502443.3.azuredatabricks.net/driver-proxy-api/o/0/0317-064723-pjqwsioo/8269/v1/chat/completions",
            "exaone-35-24b-instruct":"https://adb-4351746746502443.3.azuredatabricks.net/driver-proxy-api/o/0/0310-235012-hshis4el/8269/v1/chat/completions",
            }
        # model의 url path를 가져오기 
        base_url = url_paths.get(kwargs.get("model", ""), "model not found")

        super().__init__(
            base_url=base_url, # base_url override 해버린다
            tokenizer_backend=tokenizer_backend,
            tokenized_requests=tokenized_requests,
            **kwargs,
        )

    @cached_property
    def api_key(self, **kwargs):
        """Override this property to return the API key for the API request."""
        key = os.getenv("endpoint1_key")
        
        if key is None:
            raise ValueError(
                f"API key not found. Please set the `{self.model}_key` environment variable."
            )
        return key

    
    def loglikelihood(self, requests, **kwargs):
         raise NotImplementedError(
             "Loglikelihood (and therefore `multiple_choice`-type tasks) is not supported"
        )

@register_model("azure-endpoint-2")
class MidmChatCompletion(LocalChatCompletion):
    def __init__(
        self,
        base_url=None,
        tokenizer_backend=None,
        tokenized_requests=False,
        **kwargs,
    ):
        url_paths = {
            "midm-bitext-mini-chat": "https://adb-4351746746502443.3.azuredatabricks.net/driver-proxy-api/o/0/0317-064744-eh6q25va/8267/v1/chat/completions",
            "midm-bitext-base-chat-c04": "https://adb-4351746746502443.3.azuredatabricks.net/driver-proxy-api/o/0/0317-064554-k72lfegt/8267/v1/chat/completions",
            "midm-bitext-base-chat-c08": "https://adb-4351746746502443.3.azuredatabricks.net/driver-proxy-api/o/0/0317-064539-847rnsw0/8267/v1/chat/completions",
            "exaone-35-24b-instruct":"https://adb-4351746746502443.3.azuredatabricks.net/driver-proxy-api/o/0/0317-064723-pjqwsioo/8269/v1/chat/completions",
            }
        # model의 url path를 가져오기 
        base_url = url_paths.get(kwargs.get("model", ""), "model not found")

        super().__init__(
            base_url=base_url, # base_url override 해버린다
            tokenizer_backend=tokenizer_backend,
            tokenized_requests=tokenized_requests,
            **kwargs,
        )

    @cached_property
    def api_key(self, **kwargs):
        """Override this property to return the API key for the API request."""
        key = os.getenv("endpoint2_key")

        if key is None:
            raise ValueError(
                f"API key not found. Please set the `{self.model}_key` environment variable."
            )
        return key

    
    def loglikelihood(self, requests, **kwargs):
         raise NotImplementedError(
             "Loglikelihood (and therefore `multiple_choice`-type tasks) is not supported"
        )
   