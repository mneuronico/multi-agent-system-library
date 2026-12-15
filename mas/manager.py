from __future__ import annotations

from ._shared import *
from .components import Agent, Automation, Component, Process, Tool
from .parser import Parser
from .bots import TelegramBot, WhatsappBot
import contextlib
import functools
import math


def _scoped_to_user_id(method):
    # Public methods that take a user_id act on that user for the call only (see _user_scope).
    parameters = list(inspect.signature(method).parameters.values())
    user_param = next(p for p in parameters if p.name == "user_id")
    # Position of user_id among the arguments after self, when it can be passed positionally.
    position = (
        parameters.index(user_param) - 1
        if user_param.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        else None
    )

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        if "user_id" in kwargs:
            user_id = kwargs["user_id"]
        elif position is not None and len(args) > position:
            user_id = args[position]
        else:
            user_id = None
        with self._user_scope(user_id):
            return method(self, *args, **kwargs)

    return wrapper


class _BoundedFileCache(collections.OrderedDict):
    # Loaded history files are cached to avoid re-reading them, but a long-running bot sees an
    # unbounded number of files: keep the most recent ones within an entry and byte budget.
    max_items = 256
    max_bytes = 64 * 1024 * 1024

    def __init__(self):
        super().__init__()
        self._sizes = {}
        self._total = 0
        self._lock = threading.Lock()

    def __setitem__(self, key, value):
        size = len(value) if isinstance(value, (bytes, bytearray)) else 0
        if size > self.max_bytes // 4:
            # Too big to keep in memory (it is read from disk when needed); drop any older value
            # cached under this key so it is not served instead.
            self.pop(key, None)
            return
        with self._lock:
            if key in self:
                super().__delitem__(key)
                self._total -= self._sizes.pop(key, 0)
            super().__setitem__(key, value)
            self._sizes[key] = size
            self._total += size
            while len(self) > self.max_items or self._total > self.max_bytes:
                oldest, _ = self.popitem(last=False)
                self._total -= self._sizes.pop(oldest, 0)

    def pop(self, key, *default):
        with self._lock:
            self._total -= self._sizes.pop(key, 0)
            return super().pop(key, *default)


_PACKAGED_LIB_COPIES: Dict[str, str] = {}


def _packaged_lib_file(filename: str) -> Optional[str]:
    # Path to a file shipped in mas/lib. Regular installs return the installed file itself; only a
    # zipped install needs a copy on disk, made once per process.
    try:
        ref = resources.files("mas.lib").joinpath(filename)
        if not ref.is_file():
            return None
    except (FileNotFoundError, ModuleNotFoundError):
        return None
    try:
        return os.fspath(ref)
    except TypeError:
        cached = _PACKAGED_LIB_COPIES.get(filename)
        if cached is None or not os.path.exists(cached):
            cached = os.path.join(tempfile.mkdtemp(prefix="mas_lib_"), filename)
            with open(cached, "wb") as fp:
                fp.write(ref.read_bytes())
            _PACKAGED_LIB_COPIES[filename] = cached
        return cached


class AgentSystemManager:

    def __init__(
        self,
        config: str = None,
        imports: List[str] = None,
        base_directory: Optional[str] = None,
        verbose: bool = False,
        bootstrap_models: Optional[List[Dict[str, str]]] = None,
        api_keys_path: Optional[str] = None,
        costs_path: str = None,
        history_folder: Optional[str] = None,
        files_folder: Optional[str] = None,
        general_system_description: Optional[str] = None,
        functions: Optional[Union[str, List[str]]] = None,
        default_models: Optional[List[Dict[str, str]]] = None,
        on_update: Optional[Callable] = None,
        on_complete: Optional[Callable] = None,
        include_timestamp: Optional[bool] = None,
        max_context_messages: Optional[int] = None,
        timezone: Optional[str] = None,
        log_level=None,
        admin_user_id: Optional[str] = None,
        usage_logging: Optional[bool] = None,
        timeout: Optional[int] = None,
        model_failure_policy: Optional[Union[bool, Dict[str, Any]]] = None,
        history_mode: Optional[str] = None,
        history_rotation: Optional[str] = None,
        history_max_messages: Optional[int] = None,
        history_period: Optional[Union[str, int, float, timedelta]] = None,
        history_compression: Optional[bool] = None,
        history_provider_metadata: Optional[str] = None
    ):
        # Arguments passed explicitly always win over general_parameters in a JSON config, which in
        # turn win over the library defaults. None means "not passed".
        self._explicit_args = {
            name: value for name, value in {
                "imports": imports,
                "base_directory": base_directory,
                "api_keys_path": api_keys_path,
                "costs_path": costs_path,
                "general_system_description": general_system_description,
                "functions": functions,
                "default_models": default_models,
                "on_update": on_update,
                "on_complete": on_complete,
                "include_timestamp": include_timestamp,
                "max_context_messages": max_context_messages,
                "timezone": timezone,
                "admin_user_id": admin_user_id,
                "usage_logging": usage_logging,
                "timeout": timeout,
                "model_failure_policy": model_failure_policy,
                "history_mode": history_mode,
                "history_rotation": history_rotation,
                "history_max_messages": history_max_messages,
                "history_period": history_period,
                "history_compression": history_compression,
                "history_provider_metadata": history_provider_metadata,
            }.items()
            if value is not None
        }

        self._tls = threading.local()
        self._db_pool = {}
        self._db_locks = {}
        # Bumped whenever pooled connections are closed (import_history, reset_system,
        # clear_global_history) so every thread reconnects instead of using a closed handle.
        self._db_generation = 0
        self._db_write_lock = threading.RLock()
        self._usage_log_lock = threading.Lock()
        self._shared_history_lock = threading.RLock()
        # Shared-history writes made since start_shared_history_journal() (None: not recording).
        self._shared_history_journal: Optional[List[tuple]] = None
        # Shared-history files written since take_shared_history_dirty_paths() was last called.
        self._shared_history_dirty: set = set()
        # Which users each shared-history file holds, so a user's history is read from their own
        # files only: abs path -> (file state, set of user ids, or None when it cannot be told).
        self._shared_history_user_index: Dict[str, tuple] = {}
        self._variable_lock = threading.RLock()
        self._model_health_lock = threading.RLock()
        self._model_health: Dict[str, Dict[str, Any]] = {}
        self.variable_definitions: Dict[str, Dict[str, Any]] = {}
        self._model_failure_policy = self._default_model_failure_policy()
        self._configure_model_failure_policy(model_failure_policy)
        self.base_directory = os.path.abspath(base_directory or os.getcwd())
        self._shared_history_prefix = "shared_history"
        self._configure_history_storage(
            mode=history_mode,
            rotation=history_rotation,
            max_messages=history_max_messages,
            period=history_period,
            compression=history_compression,
            provider_metadata=history_provider_metadata,
        )
        self._usage_logging_enabled = bool(usage_logging)
        self.general_system_description = (
            general_system_description if general_system_description is not None else "This is a multi-agent system."
        )
        self.on_update = self._resolve_callable(on_update)
        self.on_complete = self._resolve_callable(on_complete)
        self.api_keys_path = None

        self.timeout = timeout

        if isinstance(config, str) and not os.path.exists(config) and self._looks_like_config_path(config):
            raise FileNotFoundError(
                f"MAS config file not found: '{config}'. Plain-text descriptions are only used to "
                "bootstrap a new system when they contain spaces and do not look like a file path."
            )

        description_mode = isinstance(config, str) and not os.path.exists(config)

        if description_mode:
            self._resolve_api_keys_path(api_keys_path)
            self._load_api_keys()

            config = self._bootstrap_from_description(
                description       = config,
                base_directory    = self.base_directory,
                default_models    = bootstrap_models,
                verbose           = verbose,
                api_keys_path     = api_keys_path
            )
        
        if log_level is not None:
            logger.setLevel(log_level)

        self._file_cache = _BoundedFileCache()
        self._component_order: List[str] = []
        self._imported_component_names = set()

        self.agents: Dict[str, Agent] = {}
        self.tools: Dict[str, Tool] = {}
        self.processes: Dict[str, Process] = {}
        self.automations: Dict[str, Automation] = {}

        self.parser = Parser()

        if default_models is None:
            default_models = [{"provider": "groq", "model": "llama-3.1-8b-instant"}]
        else:
            default_models = copy.deepcopy(default_models)

        self.default_models = default_models
        self._register_model_infos(self.default_models)

        self.imports = self._normalize_imports(imports)
        self._processed_imports = set()

        self.admin_user_id = str(admin_user_id) if admin_user_id is not None else None

        self.include_timestamp = bool(include_timestamp)
        self.max_context_messages = self._validate_max_context_messages(max_context_messages)
        self.timezone = timezone or "UTC"

        self._function_cache = {}
        self.functions = functions if functions is not None else "fns.py"

        self.costs_path = costs_path
        self.costs = {}

        if isinstance(self.functions, str):
            self.functions = [self.functions]
        else:
            self.functions = self.functions
        
        if config:
            if not os.path.isfile(config):
                raise ValueError(f"MAS config must be a path to a JSON file; '{config}' is not a file.")
            try:
                self.build_from_json(config)
            except (FileNotFoundError, json.JSONDecodeError) as e:
                logger.exception(f"System build failed: {e}")
                raise
        
        if not self.api_keys_path:
            self._resolve_api_keys_path(api_keys_path)

        try:
            self.timezone = ZoneInfo(self.timezone)
        except ZoneInfoNotFoundError as e:
            logger.warning(f"Invalid timezone {self.timezone}, defaulting to UTC. Error: {e}")
            self.timezone = ZoneInfo("UTC")

        self.api_keys: Dict[str, str] = {}
        self._load_api_keys()
        self._load_costs()

        if self.timeout is None:
            self.timeout = 120

        self._process_imports()

        if hasattr(self, 'pending_links'):
            for agent_name, tool_name in self.pending_links:
                try:
                    self.link(agent_name, tool_name)
                except ValueError as e:
                    logger.error(f"Warning: Could not link agent '{agent_name}' to tool '{tool_name}'. Error: {e}")

        self._validate_automation_steps()

        self._last_known_update = None

        if history_folder is not None:
            if os.path.isabs(history_folder):
                self.history_folder = history_folder
            else:
                self.history_folder = os.path.join(self.base_directory, history_folder)
        else:
            if getattr(self, "history_folder", None) is None:
                self.history_folder = os.path.join(self.base_directory, "history")
        os.makedirs(self.history_folder, exist_ok=True)

        if files_folder is not None:
            if os.path.isabs(files_folder):
                self.files_folder = files_folder
            else:
                self.files_folder = os.path.join(self.base_directory, files_folder)
        else:
            if getattr(self, "files_folder", None) is None:
                self.files_folder = os.path.join(self.base_directory, "files")
        os.makedirs(self.files_folder, exist_ok=True)

        if self._usage_logging_enabled:
            self.logs_folder = os.path.join(self.base_directory, "logs")
            os.makedirs(self.logs_folder, exist_ok=True)
            self._usage_log_path   = os.path.join(self.logs_folder, "usage.log")
            self._summary_log_path = os.path.join(self.logs_folder, "summary.log")

    def _recursively_parse_json_strings(self, data: Any) -> Any:
        if isinstance(data, dict):
            new_dict = {}
            for key, value in data.items():
                new_dict[key] = self._recursively_parse_json_strings(value)
            return new_dict
        elif isinstance(data, list):
            return [self._recursively_parse_json_strings(item) for item in data]
        elif isinstance(data, str):
            try:
                s = data.strip()
                if (s.startswith('{') and s.endswith('}')) or \
                   (s.startswith('[') and s.endswith(']')):
                    return json.loads(s)
            except (json.JSONDecodeError, TypeError):
                return data
        return data


    @staticmethod
    def _looks_like_config_path(text: str) -> bool:
        # A missing path (or a typo in one) must never be mistaken for a plain-text system description.
        s = text.strip()
        if not s or s.lower().endswith(".json"):
            return True
        if not any(ch.isspace() for ch in s):
            return True
        return bool(re.match(r"^(~|\.{1,2}[\\/]|[\\/]|[A-Za-z]:[\\/])", s))

    def _bootstrap_from_description(self, *, description: str,
                                    base_directory: str,
                                    default_models: Optional[List[Dict[str, str]]],
                                    verbose: bool = False,
                                    api_keys_path: Optional[str] = None) -> str:

        base_directory = os.path.abspath(base_directory)
        final_cfg_path = os.path.join(base_directory, "config.json")
        final_fns_path = os.path.join(base_directory, "fns.py")
        existing = [p for p in (final_cfg_path, final_fns_path) if os.path.exists(p)]
        if existing:
            raise FileExistsError(
                "Bootstrapping a system from a description would overwrite "
                f"{', '.join(existing)}. To load the existing system pass config='{final_cfg_path}'; "
                "to regenerate it, move or delete those files first."
            )

        readme_text = get_readme("mneuronico", "multi-agent-system-library")

        combined_input = textwrap.dedent(f"""\
            ## MAS Library README
            {readme_text}

            ## USER REQUIREMENT
            {description}

            """)
        
        if default_models is None:
            default_models = [
                {"provider": "openai", "model": "gpt-5"},
                {"provider": "google", "model": "gemini-2.5-pro"},
                {"provider": "anthropic", "model": "claude-sonnet-4"},
            ]
        elif isinstance(default_models, dict):
            default_models = [default_models]

        
        recommended_models = {
            "openai": "gpt-5-nano",
            "openrouter": "openai/gpt-5-nano",
            "google": "gemini-2.5-flash",
            "anthropic": "claude-sonnet-4",
            "deepseek": "deepseek-chat",
            "groq": "openai/gpt-oss-120b",
            "wavespeed": "moonshotai/kimi-k2.5",
            "nvidia": "nvidia/llama-3.1-nemotron-nano-8b-v1"
        }
        potential_providers = ["openai", "openrouter", "google", "anthropic", "deepseek", "groq", "wavespeed", "nvidia"]

        available_providers = [p for p in potential_providers if self.get_key(p)]
        available_providers_str = ", ".join(available_providers) or "None"

        context_prompt = textwrap.dedent(f"""
        ## System Context & Constraints
        You must generate a `config.json` file. Pay close attention to these rules:

        1.  **Available API Providers:** The user has API keys for the following providers ONLY: **{available_providers_str}**. You MUST NOT include any other providers in the `default_models` list. If the list of available providers is empty, create an empty `default_models` list.
        2.  **Recommended Models:** When choosing models for the `default_models` list, you MUST use these preferred models. Select only from your list of available providers:
            - openai: {recommended_models['openai']}
            - openrouter: {recommended_models['openrouter']}
            - google: {recommended_models['google']}
            - anthropic: {recommended_models['anthropic']}
            - deepseek: {recommended_models['deepseek']}
            - groq: {recommended_models['groq']}
            - wavespeed: {recommended_models['wavespeed']}
            - nvidia: {recommended_models['nvidia']}
        3.  **Functions File:** If your configuration requires custom functions, include them in the `fns` list as full Python source code strings. Ensure that any function you reference in the components is defined here. If those functions rely on external libraries, include the necessary import statements at the top of the `fns.py` file and list the required pip packages in a comment. Never install packages or run shell commands from the generated code.
        4.  **Processes and Tools:** Remember that ALL Tool components require that a previous component's outputs have keys that match the inputs required by that tool. Sometimes this means requiring outputs for an agent that produces those tool inputs. Sometimes that means building a Process that converts something (for example, the user message) into the correct tool input format. Inside process or tool functions, you can use the manager passed as an argument, and in particular manager.read() might be useful to get info out of messages and blocks (check the docs).
        """)

        original_system_prompt = (
            "You are `system_writer`, an expert MAS engineer.\n"
            "Your job is to read the user's requirement and the MAS library README, then use the provided context and constraints to create a valid system configuration.\n"
            "You must OUTPUT **ONE** JSON object with exactly these keys:\n"
            "  general_parameters -> A JSON object for the config.\n"
            "  components         -> A list of MAS component definitions.\n"
            "  fns                -> A list of strings, where each string is the full Python source for a function.\n"
            "Return NOTHING ELSE. No markdown, no explanations, just the raw JSON object."
        )

        bootstrap_cfg = {
            "general_parameters": {
                "base_directory": base_directory,
                "default_models": default_models
            },
            "components": [
                {
                    "type": "agent",
                    "name": "system_writer",
                    "system": f"{original_system_prompt}\n\n{context_prompt}",
                    "required_outputs": {
                        "general_parameters": "Block for config.json, respecting the provided constraints.",
                        "components": "Component list for the user's requirement.",
                        "fns": "Python functions needed by the components."
                    }
                }
            ]
        }

        sub_mgr = None
        # The bootstrap agent keeps its config, history and files in a private temp dir so it
        # never touches (or deletes) anything that already lives under base_directory.
        bootstrap_dir = tempfile.mkdtemp(prefix="mas_bootstrap_")
        bootstrap_cfg_path = os.path.join(bootstrap_dir, "_bootstrap_config.json")

        try:
            with open(bootstrap_cfg_path, "w", encoding="utf-8") as fp:
                json.dump(bootstrap_cfg, fp, indent=2)

            sub_mgr = AgentSystemManager(config=bootstrap_cfg_path,
                                        base_directory=base_directory,
                                        api_keys_path=self.api_keys_path,
                                        history_folder=os.path.join(bootstrap_dir, "history"),
                                        files_folder=os.path.join(bootstrap_dir, "files"))

            blocks = sub_mgr.run(
                input=combined_input,
                component_name="system_writer",
                verbose = verbose
            )

            agent_payload = None
            raw_payload_excerpt = None
            for blk in blocks:
                if blk.get("type") == "text":
                    raw = blk.get("content")
                    if isinstance(raw, dict):
                        agent_payload = raw
                        try:
                            raw_payload_excerpt = json.dumps(raw, ensure_ascii=False)
                        except TypeError:
                            raw_payload_excerpt = str(raw)
                    else:
                        raw_payload_excerpt = str(raw)
                        try:
                            agent_payload = json.loads(raw)
                        except (TypeError, json.JSONDecodeError):
                            agent_payload = None
                    break

            if raw_payload_excerpt and len(raw_payload_excerpt) > 500:
                raw_payload_excerpt = raw_payload_excerpt[:497] + '...'

            if not isinstance(agent_payload, dict):
                detail = f" Received payload: {raw_payload_excerpt}" if raw_payload_excerpt else ""
                raise RuntimeError("system_writer did not return a valid JSON object with the expected keys." + detail)

            cleaned_payload = self._recursively_parse_json_strings(agent_payload)

            required_keys = ("general_parameters", "components", "fns")
            missing = [key for key in required_keys if key not in cleaned_payload]
            if missing:
                available = ", ".join(map(str, cleaned_payload.keys())) or 'none'
                raise RuntimeError(
                    f"system_writer output is missing required sections after parsing: "
                    f"{', '.join(missing)}. Available keys: {available}."
                )

            gp       = cleaned_payload["general_parameters"]
            comps    = cleaned_payload["components"]
            fns_list = cleaned_payload["fns"]

            if isinstance(gp, dict):
                # Generated files must stay where the user asked for them.
                gp.pop("base_directory", None)

            with open(final_cfg_path, "x", encoding="utf-8") as fp:
                json.dump({"general_parameters": gp, "components": comps}, fp, indent=2)

            if isinstance(fns_list, list):
                with open(final_fns_path, "x", encoding="utf-8") as fp:
                    fp.write("\n\n".join(map(str, fns_list)))

            logger.warning(
                f"[Manager] Generated {final_cfg_path} and {final_fns_path} from a description. "
                "Review them: fns.py is LLM-written code and runs when the system loads."
            )
            return final_cfg_path

        finally:
            if sub_mgr:
                try:
                    sub_mgr._close_all_db_conns()
                except Exception:
                    pass
            shutil.rmtree(bootstrap_dir, ignore_errors=True)

    def _resolve_api_keys_path(self, api_keys_path):
        if api_keys_path is None:
            env_path = os.path.join(self.base_directory, ".env")
            json_path = os.path.join(self.base_directory, "api_keys.json")
            
            if os.path.exists(env_path):
                self.api_keys_path = env_path
            elif os.path.exists(json_path):
                self.api_keys_path = json_path
            else:
                self.api_keys_path = None
        else:
            if os.path.isabs(api_keys_path):
                self.api_keys_path = api_keys_path
            else:
                self.api_keys_path = os.path.join(self.base_directory, api_keys_path)

    def _process_imports(self):
        for import_str in self.imports:
            self._process_single_import(import_str)

    def _uid(self):
        return getattr(self._tls, "current_user_id", None)
    
    def _process_single_import(self, import_str: str):
        if import_str in self._processed_imports:
            return
        self._processed_imports.add(import_str)

        file_part = import_str.strip()
        components = None

        if "->" in import_str:
            file_part, single_comp = import_str.split("->", 1)
            file_part = file_part.strip()
            single_comp = single_comp.strip()
            components = [single_comp]
        
        elif "?" in import_str:
            file_part, comps_part = import_str.split("?", 1)
            file_part = file_part.strip()
            comps_part = comps_part.strip()
            if comps_part.startswith("[") and comps_part.endswith("]"):
                inside = comps_part[1:-1].strip()
                if inside:
                    components = [c.strip() for c in inside.split(",") if c.strip()]
                else:
                    components = None

        base, ext = os.path.splitext(file_part)
        if not ext:
            ext = ".json"
            file_part = base + ext
        
        resolved_json_path = None
        if not os.path.isabs(file_part):
            candidate_local = os.path.join(self.base_directory, file_part)
            candidate_local = os.path.normpath(candidate_local)
            if os.path.exists(candidate_local):
                resolved_json_path = candidate_local
            else:
                short_name = os.path.splitext(os.path.basename(file_part))[0]
                resolved_json_path = self._load_local_json_if_exists(short_name)
        else:
            if os.path.exists(file_part):
                resolved_json_path = file_part

        if not resolved_json_path:
            raise FileNotFoundError(f"Could not locate JSON file for '{file_part}' "
                                    f"locally or in GitHub 'lib' folder.")

        # The imported config is loaded by a throwaway manager. It resolves relative function paths
        # against this manager's base directory and keeps its (unused) history folders private.
        scratch_dir = tempfile.mkdtemp(prefix="mas_import_")
        try:
            temp_manager = AgentSystemManager(
                config=resolved_json_path,
                base_directory=self.base_directory,
                history_folder=os.path.join(scratch_dir, "history"),
                files_folder=os.path.join(scratch_dir, "files"),
            )
            self._merge_imported_components(temp_manager, components)
        finally:
            shutil.rmtree(scratch_dir, ignore_errors=True)

    def _load_local_json_if_exists(self, filename_no_ext: str) -> str:
        return _packaged_lib_file(f"{filename_no_ext}.json")
    
    def _merge_imported_components(self, other_mgr, only_names):
        for key, definition in getattr(other_mgr, "variable_definitions", {}).items():
            if key not in self.variable_definitions:
                self.variable_definitions[key] = copy.deepcopy(definition)

        imported_general = getattr(other_mgr, "_json_general_parameters", set())
        for name, agent_obj in other_mgr.agents.items():
            if only_names and name not in only_names:
                continue
            if name not in self.agents:
                self._adopt_imported_agent(other_mgr, agent_obj, imported_general)
                agent_obj.manager = self
                self.agents[name] = agent_obj
                self._component_order.append(name)
                self._imported_component_names.add(name)

        for name, tool_obj in other_mgr.tools.items():
            if only_names and name not in only_names:
                continue
            if name not in self.tools:
                tool_obj.manager = self
                self.tools[name] = tool_obj
                self._component_order.append(name)
                self._imported_component_names.add(name)

        for name, proc_obj in other_mgr.processes.items():
            if only_names and name not in only_names:
                continue
            if name not in self.processes:
                proc_obj.manager = self
                self.processes[name] = proc_obj
                self._component_order.append(name)
                self._imported_component_names.add(name)

        for name, auto_obj in other_mgr.automations.items():
            if only_names and name not in only_names:
                continue
            if name not in self.automations:
                auto_obj.manager = self
                self.automations[name] = auto_obj
                self._component_order.append(name)
                self._imported_component_names.add(name)

    def _adopt_imported_agent(self, other_mgr, agent, imported_general) -> None:
        # Settings the imported agent only got from its loader's defaults follow this manager's
        # configuration (models, timeout, timestamps, system description), unless the imported
        # file set them in its own general_parameters.
        inherited = getattr(agent, "_inherited_settings", set())
        if "models" in inherited and "default_models" not in imported_general:
            agent.models = copy.deepcopy(self.default_models)
            self._register_model_infos(agent.models)
        if "timeout" in inherited and "timeout" not in imported_general and self.timeout is not None:
            agent.timeout = self.timeout
        if "include_timestamp" in inherited and "include_timestamp" not in imported_general:
            agent.include_timestamp = self.include_timestamp
        if "max_context_messages" in inherited and "max_context_messages" not in imported_general:
            agent.max_context_messages = self.max_context_messages
        if "general_system_description" not in imported_general:
            suffix = other_mgr._agent_prompt_suffix(agent)
            agent.general_system_description = self.general_system_description
            agent.system_prompt = self._build_agent_prompt(
                self.general_system_description,
                agent.name,
                agent.system_prompt_original,
                agent.required_outputs,
            ) + suffix

    def _component_exists(self, name: str) -> bool:
        return any(
            name in getattr(self, registry)
            for registry in ['agents', 'tools', 'processes', 'automations']
        )

    def _resolve_callable(self, func):
        if isinstance(func, str) and ":" in func:
            return self._get_function_from_string(func)
        elif callable(func):
            return func
        return None

    def _invoke_callback(
        self,
        callback: Optional[Callable],
        messages,
        manager=None,
        params: Optional[Dict] = None,
    ):
        if not callback:
            return None

        manager = manager or self
        try:
            sig = inspect.signature(callback)
        except (TypeError, ValueError):
            if params is not None:
                return callback(messages, manager, params)
            return callback(messages, manager)

        parameters = list(sig.parameters.values())
        accepts_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in parameters)
        positional = [
            p for p in parameters
            if p.kind in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]

        if accepts_varargs or len(positional) >= 3:
            if params is not None:
                return callback(messages, manager, params)
            return callback(messages, manager)
        if len(positional) == 2:
            return callback(messages, manager)
        if len(positional) == 1:
            return callback(messages)
        return callback()
        
    def clear_file_cache(self):
        self._file_cache = _BoundedFileCache()
        
    def to_string(self) -> str:
        components_details = []

        for category, components in [
            ("Agents", self.agents),
            ("Tools", self.tools),
            ("Processes", self.processes),
            ("Automations", self.automations),
        ]:
            if components:
                components_details.append(f"{category}:\n")
                for name, component in components.items():
                    components_details.append(f"  {component.to_string()}\n")

        components_summary = "".join(components_details) if components_details else "No components registered."

        return (
            f"AgentSystemManager(\n"
            f"  Base Directory: {self.base_directory}\n"
            f"  Current User ID: {self._uid()}\n"
            f"  General System Description: {self.general_system_description}\n\n"
            f"Components:\n"
            f"{components_summary}\n"
            f")"
        )

    def _load_api_keys(self):
        self.api_keys = {}

        if self.api_keys_path is None or not os.path.exists(self.api_keys_path):
            return
        
        if self.api_keys_path.endswith('.json'):
            try:
                with open(self.api_keys_path, "r", encoding="utf-8") as f:
                    self.api_keys = json.load(f)
            except OSError as e:
                logger.error(f"Error opening API keys file: {e}")
            except json.JSONDecodeError as e:
                logger.error(f"Error decoding JSON from {self.api_keys_path}: {e}")

        elif '.env' in self.api_keys_path:
            # Keys stay with this manager (get_key() prefers them over the environment), so two
            # managers with different .env files no longer overwrite each other's keys. They are
            # also exported for user code that reads os.environ, without replacing variables the
            # process already has.
            values = dotenv_values(self.api_keys_path)
            self.api_keys = {key: value for key, value in values.items() if value is not None}
            for key, value in self.api_keys.items():
                os.environ.setdefault(key, value)
        else:
            raise ValueError(f"Unsupported API keys format: {self.api_keys_path}")
        
    def _load_costs(self):
        if self.costs_path and os.path.exists(self.costs_path):
            try:
                with open(self.costs_path, "r", encoding="utf-8") as f:
                    self.costs = json.load(f)
            except Exception as e:
                logger.warning(f"Could not read costs file: {e}")
                self.costs = {}
        else:
            auto = os.path.join(self.base_directory, "costs.json")
            if os.path.exists(auto):
                self.costs_path = auto
                self._load_costs()
            else:
                self.costs = {}

    def _price_for_model(self, provider: str, model: str):
        prov = self.costs.get("models", {}).get(provider.lower(), {})
        mdl  = prov.get(model, {})
        in_p  = mdl.get("input_per_1m", 0.0)
        out_p = mdl.get("output_per_1m", 0.0)
        return in_p / 1_000_000.0, out_p / 1_000_000.0

    def _price_for_tool(self, tool_name: str):
        return self.costs.get("tools", {}).get(tool_name, {}).get("per_call", 0.0)

    def _price_for_stt(self, provider: str, model: str):
        return (
            self.costs.get("stt", {})
                    .get(provider.lower(), {})
                    .get(model, {})
                    .get("per_minute", 0.0)
        )
    
    def _log_stt_call(self,
                      provider: str,
                      model: str,
                      seconds: float,
                      transcription: str):
        usd = round(self._price_for_stt(provider, model) *
                    (seconds / 60.0), 10)

        blocks = self._to_blocks({"transcription": transcription},
                                 user_id=self._active_user_id())
        blocks[0].setdefault("metadata", {})
        md = blocks[0]["metadata"]
        md["usd_cost"] = usd
        md["seconds"]  = seconds

        self._save_message(
            self._get_user_db(),
            role   = f"stt_{provider.lower()}",
            content= blocks,
            type   = "tool",
            model  = f"stt:{provider}:{model}"
        )

    def cost_model_call(self, provider, model, in_tokens, out_tokens):
        in_pp, out_pp = self._price_for_model(provider, model)
        return round(in_tokens * in_pp + out_tokens * out_pp, 10)

    def cost_tool_call(self, tool_name):
        return self._price_for_tool(tool_name)

    def _default_model_failure_policy(self) -> Dict[str, Any]:
        return {
            "enabled": True,
            "base_cooldown_seconds": 60.0,
            "min_cooldown_seconds": 30.0,
            "max_cooldown_seconds": 1800.0,
            "failure_half_life_seconds": 600.0,
            "history_retention_seconds": 3600.0,
            "failure_weights": {
                "rate_limit": 1.5,
                "auth": 3.0,
                "server": 1.0,
                "timeout": 1.0,
                "network": 0.8,
                "invalid_response": 0.7,
                "missing_api_key": 3.0,
                "unknown": 1.0,
            },
        }

    def _configure_model_failure_policy(self, policy: Optional[Union[bool, Dict[str, Any]]]) -> None:
        merged = copy.deepcopy(self._default_model_failure_policy())

        if isinstance(policy, bool):
            merged["enabled"] = policy
        elif policy is not None:
            if not isinstance(policy, dict):
                raise ValueError("general_parameters.model_failure_policy must be a JSON object or boolean.")

            scalar_keys = {
                "enabled",
                "base_cooldown_seconds",
                "min_cooldown_seconds",
                "max_cooldown_seconds",
                "failure_half_life_seconds",
                "history_retention_seconds",
            }
            for key in scalar_keys:
                if key in policy:
                    merged[key] = policy[key]

            weights = policy.get("failure_weights")
            if isinstance(weights, dict):
                for name, weight in weights.items():
                    merged["failure_weights"][str(name)] = float(weight)

        merged["enabled"] = bool(merged.get("enabled", True))
        for key in (
            "base_cooldown_seconds",
            "min_cooldown_seconds",
            "max_cooldown_seconds",
            "failure_half_life_seconds",
            "history_retention_seconds",
        ):
            merged[key] = max(0.0, float(merged.get(key, 0.0)))

        if merged["max_cooldown_seconds"] <= 0:
            merged["max_cooldown_seconds"] = 1800.0
        if merged["min_cooldown_seconds"] > merged["max_cooldown_seconds"]:
            merged["min_cooldown_seconds"] = merged["max_cooldown_seconds"]
        if merged["base_cooldown_seconds"] <= 0:
            merged["base_cooldown_seconds"] = merged["min_cooldown_seconds"] or 1.0
        if merged["failure_half_life_seconds"] <= 0:
            merged["failure_half_life_seconds"] = 600.0
        if merged["history_retention_seconds"] <= 0:
            merged["history_retention_seconds"] = max(
                merged["failure_half_life_seconds"] * 6,
                merged["max_cooldown_seconds"],
            )

        with self._model_health_lock:
            self._model_failure_policy = merged

    def _model_health_now(self) -> float:
        return datetime.now(timezone.utc).timestamp()

    def _model_provider_and_name(
        self,
        model_info: Optional[Dict[str, Any]] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None
    ):
        info = model_info or {}
        provider_name = provider or info.get("provider")
        model_name = model or info.get("model")
        provider_name = str(provider_name or "").lower()
        model_name = str(model_name or "")
        return provider_name, model_name

    def _model_base_url(self, model_info: Optional[Dict[str, Any]]) -> Optional[str]:
        if not isinstance(model_info, dict):
            return None
        for key in ("base_url", "api_base", "api_base_url"):
            value = model_info.get(key)
            if value:
                return str(value).rstrip("/").lower()
        return None

    def _model_health_key(
        self,
        model_info: Optional[Dict[str, Any]] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None
    ) -> str:
        provider_name, model_name = self._model_provider_and_name(model_info, provider, model)
        if not provider_name or not model_name:
            raise ValueError("Model health entries require both provider and model.")
        base_url = self._model_base_url(model_info)
        parts = [provider_name, model_name]
        if base_url:
            parts.append(base_url)
        return "::".join(parts)

    def _empty_model_health_entry(
        self,
        key: str,
        provider: str,
        model: str,
        base_url: Optional[str]
    ) -> Dict[str, Any]:
        return {
            "key": key,
            "provider": provider,
            "model": model,
            "base_url": base_url,
            "registered": True,
            "failure_events": [],
            "success_events": [],
            "consecutive_failures": 0,
            "last_failure_at": None,
            "last_success_at": None,
            "cooldown_until": None,
            "cooldown_seconds": 0.0,
            "last_error": None,
        }

    def _ensure_model_health_entry_unlocked(
        self,
        model_info: Optional[Dict[str, Any]] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None
    ) -> Dict[str, Any]:
        provider_name, model_name = self._model_provider_and_name(model_info, provider, model)
        key = self._model_health_key(model_info, provider_name, model_name)
        base_url = self._model_base_url(model_info)
        entry = self._model_health.get(key)
        if entry is None:
            entry = self._empty_model_health_entry(key, provider_name, model_name, base_url)
            self._model_health[key] = entry
        else:
            entry["registered"] = True
            entry["provider"] = provider_name
            entry["model"] = model_name
            entry["base_url"] = base_url
        return entry

    def _register_model_infos(self, models: Optional[List[Dict[str, Any]]]) -> None:
        if not models:
            return
        with self._model_health_lock:
            for model_info in models:
                if not isinstance(model_info, dict):
                    continue
                try:
                    self._ensure_model_health_entry_unlocked(model_info)
                except ValueError:
                    continue

    def _prune_model_health_events_unlocked(self, entry: Dict[str, Any], now: float) -> None:
        policy = self._model_failure_policy
        retention = max(
            float(policy.get("history_retention_seconds", 3600.0)),
            float(policy.get("max_cooldown_seconds", 1800.0)),
        )
        for key in ("failure_events", "success_events"):
            entry[key] = [
                event
                for event in entry.get(key, [])
                if now - float(event.get("at", 0.0)) <= retention
            ]

    def _model_status_from_entry_unlocked(self, entry: Dict[str, Any], now: float) -> Dict[str, Any]:
        cooldown_until = entry.get("cooldown_until")
        remaining = 0.0
        if cooldown_until is not None:
            remaining = max(0.0, float(cooldown_until) - now)
        in_cooldown = bool(
            self._model_failure_policy.get("enabled", True)
            and cooldown_until is not None
            and remaining > 0
        )
        return {
            "key": entry["key"],
            "provider": entry["provider"],
            "model": entry["model"],
            "base_url": entry.get("base_url"),
            "in_cooldown": in_cooldown,
            "cooldown_until": cooldown_until if in_cooldown else None,
            "cooldown_seconds_remaining": remaining if in_cooldown else 0.0,
            "consecutive_failures": entry.get("consecutive_failures", 0),
            "last_failure_at": entry.get("last_failure_at"),
            "last_success_at": entry.get("last_success_at"),
            "last_error": copy.deepcopy(entry.get("last_error")),
        }

    def _model_availability_entries_unlocked(
        self,
        models: Optional[List[Dict[str, Any]]],
        now: float
    ) -> List[Dict[str, Any]]:
        entries = []
        for index, model_info in enumerate(models or []):
            if not isinstance(model_info, dict):
                continue
            try:
                entry = self._ensure_model_health_entry_unlocked(model_info)
            except ValueError:
                continue
            self._prune_model_health_events_unlocked(entry, now)
            entries.append({
                "index": index,
                "model_info": model_info,
                "status": self._model_status_from_entry_unlocked(entry, now),
            })
        return entries

    def order_models_for_availability(
        self,
        models: Optional[List[Dict[str, Any]]]
    ) -> List[Dict[str, Any]]:
        now = self._model_health_now()
        with self._model_health_lock:
            entries = self._model_availability_entries_unlocked(models, now)
            if not self._model_failure_policy.get("enabled", True):
                return [entry["model_info"] for entry in entries]

            available = [entry for entry in entries if not entry["status"]["in_cooldown"]]
            cooled = [entry for entry in entries if entry["status"]["in_cooldown"]]
            if available:
                ordered = available + sorted(
                    cooled,
                    key=lambda entry: (
                        entry["status"].get("cooldown_until") or float("inf"),
                        entry["index"],
                    ),
                )
            else:
                ordered = sorted(
                    entries,
                    key=lambda entry: (
                        entry["status"].get("cooldown_until") or float("inf"),
                        entry["index"],
                    ),
                )
            return [entry["model_info"] for entry in ordered]

    def prepare_model_attempts(
        self,
        models: Optional[List[Dict[str, Any]]]
    ) -> List[Dict[str, Any]]:
        now = self._model_health_now()
        with self._model_health_lock:
            entries = self._model_availability_entries_unlocked(models, now)
            if not self._model_failure_policy.get("enabled", True):
                return [
                    {
                        "model_info": entry["model_info"],
                        "skip": False,
                        "skip_reason": None,
                        "status": copy.deepcopy(entry["status"]),
                    }
                    for entry in entries
                ]

            available = [entry for entry in entries if not entry["status"]["in_cooldown"]]
            if available:
                return [
                    {
                        "model_info": entry["model_info"],
                        "skip": entry["status"]["in_cooldown"],
                        "skip_reason": "recent_failure_cooldown" if entry["status"]["in_cooldown"] else None,
                        "status": copy.deepcopy(entry["status"]),
                    }
                    for entry in entries
                ]

            if not entries:
                return []

            selected = min(
                entries,
                key=lambda entry: (
                    entry["status"].get("cooldown_until") or float("inf"),
                    entry["index"],
                ),
            )
            prepared = [{
                "model_info": selected["model_info"],
                "skip": False,
                "skip_reason": None,
                "status": copy.deepcopy(selected["status"]),
            }]
            for entry in entries:
                if entry is selected:
                    continue
                prepared.append({
                    "model_info": entry["model_info"],
                    "skip": True,
                    "skip_reason": "recent_failure_cooldown",
                    "status": copy.deepcopy(entry["status"]),
                })
            return prepared

    def _first_provider_error(self, metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if not isinstance(metadata, dict):
            return {"type": "unknown", "message": ""}
        errors = metadata.get("errors")
        if isinstance(errors, list) and errors:
            first = errors[0]
            if isinstance(first, dict):
                return first
            return {"type": "unknown", "message": str(first)}
        error = metadata.get("error")
        if isinstance(error, dict):
            return error
        if error is not None:
            return {"type": "unknown", "message": str(error)}
        return {"type": "unknown", "message": ""}

    def _classify_model_failure(self, metadata: Optional[Dict[str, Any]]) -> str:
        status_code = None
        if isinstance(metadata, dict) and metadata.get("status_code") is not None:
            try:
                status_code = int(metadata.get("status_code"))
            except (TypeError, ValueError):
                status_code = None

        error = self._first_provider_error(metadata)
        error_type = str(error.get("type") or "").lower()
        message = str(error.get("message") or "").lower()
        combined = f"{error_type} {message}"

        if error_type == "missing_api_key":
            return "missing_api_key"
        if status_code == 429 or "rate limit" in combined or "quota" in combined:
            return "rate_limit"
        if status_code in (401, 403) or "unauthorized" in combined or "forbidden" in combined:
            return "auth"
        if status_code is not None and status_code >= 500:
            return "server"
        if "timeout" in combined or "timed out" in combined:
            return "timeout"
        if any(token in combined for token in ("connection", "network", "dns", "temporarily unavailable")):
            return "network"
        if any(token in error_type for token in ("jsondecode", "keyerror", "indexerror", "typeerror")):
            return "invalid_response"
        return "unknown"

    def _compute_model_cooldown_unlocked(
        self,
        failure_events: List[Dict[str, Any]],
        now: float
    ) -> float:
        policy = self._model_failure_policy
        half_life = max(float(policy.get("failure_half_life_seconds", 600.0)), 1.0)
        score = 0.0
        for event in failure_events:
            age = max(0.0, now - float(event.get("at", now)))
            decay = math.exp(-math.log(2) * age / half_life)
            score += float(event.get("weight", 1.0)) * decay

        base = float(policy.get("base_cooldown_seconds", 60.0))
        min_cooldown = float(policy.get("min_cooldown_seconds", 30.0))
        max_cooldown = float(policy.get("max_cooldown_seconds", 1800.0))
        cooldown = base * (2 ** max(0.0, score - 1.0))
        if not math.isfinite(cooldown):
            cooldown = max_cooldown
        return max(min_cooldown, min(max_cooldown, cooldown))

    def record_model_failure(
        self,
        provider: str,
        model: str,
        model_info: Optional[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]]
    ) -> None:
        if isinstance(metadata, dict) and metadata.get("skipped"):
            return

        now = self._model_health_now()
        with self._model_health_lock:
            entry = self._ensure_model_health_entry_unlocked(model_info, provider, model)
            self._prune_model_health_events_unlocked(entry, now)

            failure_type = self._classify_model_failure(metadata)
            weights = self._model_failure_policy.get("failure_weights", {})
            weight = float(weights.get(failure_type, weights.get("unknown", 1.0)))
            provider_error = self._first_provider_error(metadata)
            status_code = metadata.get("status_code") if isinstance(metadata, dict) else None
            last_error = {
                "type": failure_type,
                "provider_error_type": provider_error.get("type"),
                "message": provider_error.get("message"),
                "status_code": status_code,
            }
            event = {
                "at": now,
                "type": failure_type,
                "weight": weight,
                "error": copy.deepcopy(last_error),
            }

            entry["failure_events"].append(event)
            entry["consecutive_failures"] = int(entry.get("consecutive_failures") or 0) + 1
            entry["last_failure_at"] = now
            entry["last_error"] = last_error

            if self._model_failure_policy.get("enabled", True):
                cooldown = self._compute_model_cooldown_unlocked(entry["failure_events"], now)
                entry["cooldown_seconds"] = cooldown
                entry["cooldown_until"] = now + cooldown

    def record_model_success(
        self,
        provider: str,
        model: str,
        model_info: Optional[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        now = self._model_health_now()
        with self._model_health_lock:
            entry = self._ensure_model_health_entry_unlocked(model_info, provider, model)
            self._prune_model_health_events_unlocked(entry, now)
            entry["success_events"].append({"at": now})
            entry["consecutive_failures"] = 0
            entry["last_success_at"] = now
            entry["cooldown_until"] = None
            entry["cooldown_seconds"] = 0.0
            entry["last_error"] = None

    def get_model_health(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        model_info: Optional[Dict[str, Any]] = None
    ) -> Optional[Union[Dict[str, Any], Dict[str, Dict[str, Any]]]]:
        now = self._model_health_now()
        provider_name = str(provider).lower() if provider is not None else None

        with self._model_health_lock:
            for entry in self._model_health.values():
                self._prune_model_health_events_unlocked(entry, now)

            if model_info is not None or (provider_name and model):
                key = self._model_health_key(model_info, provider_name, model)
                entry = self._model_health.get(key)
                if entry is None:
                    return None
                return self._public_model_health_snapshot_unlocked(entry, now)

            snapshots = {
                key: self._public_model_health_snapshot_unlocked(entry, now)
                for key, entry in self._model_health.items()
                if provider_name is None or entry.get("provider") == provider_name
            }
            return snapshots

    def _public_model_health_snapshot_unlocked(
        self,
        entry: Dict[str, Any],
        now: float
    ) -> Dict[str, Any]:
        snapshot = copy.deepcopy(entry)
        status = self._model_status_from_entry_unlocked(entry, now)
        snapshot.update(status)
        snapshot["failure_count"] = len(snapshot.get("failure_events", []))
        snapshot["success_count"] = len(snapshot.get("success_events", []))
        return snapshot

    def clear_model_health(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        model_info: Optional[Dict[str, Any]] = None
    ) -> None:
        provider_name = str(provider).lower() if provider is not None else None
        with self._model_health_lock:
            if model_info is None and provider_name is None and model is None:
                self._model_health.clear()
                return

            if model_info is None and provider_name is not None and model is None:
                for key in list(self._model_health.keys()):
                    if self._model_health[key].get("provider") == provider_name:
                        del self._model_health[key]
                return

            key = self._model_health_key(model_info, provider_name, model)
            self._model_health.pop(key, None)
    
    def _now_iso(self):
        return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")

    def _write_usage_entry(self, entry: dict, force_summary: bool = False):
        entry["ts"] = self._now_iso()
        with self._usage_log_lock:
            with open(self._usage_log_path, "a", encoding="utf-8") as fp:
                fp.write(json.dumps(entry, ensure_ascii=False) + "\n")

            lines_since = getattr(self, "_lines_since_refresh", 0) + 1
            self._lines_since_refresh = lines_since
            refresh = force_summary or lines_since >= 100
            if refresh:
                self._lines_since_refresh = 0

        if refresh:
            self._refresh_cost_summary()

    def _iter_usage_rows(self):
        if not os.path.isfile(self._usage_log_path):
            return
        with open(self._usage_log_path, encoding="utf-8") as fp:
            for line in fp:
                try:
                    yield json.loads(line)
                except Exception:
                    continue

    def _bucket_for(self, ts_iso, span):
        ts = datetime.fromisoformat(ts_iso.replace("Z", "+00:00"))
        now = datetime.now(timezone.utc)
        delta = now - ts
        return {
            "minute":  delta.total_seconds() <= 60,
            "hour":    delta.total_seconds() <= 3600,
            "day":     delta.total_seconds() <= 86400,
            "week":    delta.total_seconds() <= 604800,
            "month":   delta.total_seconds() <= 2_592_000,   # 30d
            "year":    delta.total_seconds() <= 31_536_000   # 365d
        }[span]

    def _refresh_cost_summary(self):
        spans = ["minute", "hour", "day", "week", "month", "year", "lifetime"]
        agg   = {s: collections.defaultdict(lambda: {
                    "calls":0, "input_tokens":0, "output_tokens":0,
                    "seconds":0, "usd_cost":0.0}) for s in spans}

        for row in self._iter_usage_rows():
            for span in spans:
                if span == "lifetime" or self._bucket_for(row["ts"], span):
                    key = row["id"]
                    bucket = agg[span][key]
                    bucket["calls"]         += 1
                    bucket["usd_cost"]      += row.get("cost", 0.0)
                    bucket["input_tokens"]  += row.get("in_toks", 0)
                    bucket["output_tokens"] += row.get("out_toks", 0)
                    bucket["seconds"]       += row.get("seconds", 0)

        summary = {}
        for span, data in agg.items():
            total_cost = sum(v["usd_cost"] for v in data.values())
            users      = {row["user"] for row in self._iter_usage_rows()
                        if span == "lifetime" or self._bucket_for(row["ts"], span)}
            avg_per_user = total_cost / max(len(users), 1)

            summary[span] = {
                "overall_cost": round(total_cost, 6),
                "avg_cost_per_user": round(avg_per_user, 6),
                "by_id": {k: {**v, "usd_cost": round(v["usd_cost"], 6)} for k, v in data.items()}
            }

        with open(self._summary_log_path, "w", encoding="utf-8") as fp:
            json.dump(summary, fp, indent=2, ensure_ascii=False)

    def _log_if_enabled(self, entry: dict):
        if self._usage_logging_enabled:
            self._write_usage_entry(entry)

    def get_cost_report(self, span="lifetime", user=None, model_or_tool=None):
        if not self._usage_logging_enabled or not hasattr(self, "_summary_log_path"):
            raise RuntimeError("Cost reports need usage logging: create the manager with usage_logging=True.")
        self._refresh_cost_summary()
        with open(self._summary_log_path, encoding="utf-8") as fp:
            data = json.load(fp)
        span_data = data.get(span, {})
        if user or model_or_tool:
            # build filtered ad-hoc from raw lines
            result = {"overall_cost": 0, "avg_cost_per_user": 0, "by_id": {}}
            users_set = set()
            for row in self._iter_usage_rows():
                if span != "lifetime" and not self._bucket_for(row["ts"], span):
                    continue
                if user and row["user"] != str(user):
                    continue
                if model_or_tool and row["id"] != model_or_tool:
                    continue
                bucket = result["by_id"].setdefault(row["id"], {
                    "calls":0,"input_tokens":0,"output_tokens":0,"seconds":0,"usd_cost":0.0})
                bucket["calls"]        += 1
                bucket["usd_cost"]     += row.get("cost", 0.0)
                bucket["input_tokens"] += row.get("in_toks", 0)
                bucket["output_tokens"]+= row.get("out_toks",0)
                bucket["seconds"]      += row.get("seconds",0)
                result["overall_cost"] += row.get("cost", 0.0)
                users_set.add(row["user"])
            if users_set:
                result["avg_cost_per_user"] = round(result["overall_cost"]/len(users_set),6)
            result["overall_cost"] = round(result["overall_cost"],6)
            for v in result["by_id"].values():
                v["usd_cost"] = round(v["usd_cost"],6)
            return result
        return span_data

    def _normalize_history_mode(self, mode: Optional[str]) -> str:
        raw = "per_user" if mode is None else str(mode).strip().lower().replace("-", "_")
        aliases = {
            "per_user": "per_user",
            "peruser": "per_user",
            "user": "per_user",
            "user_id": "per_user",
            "by_user": "per_user",
            "shared": "shared",
            "global": "shared",
            "all_users": "shared",
            "allusers": "shared",
            "aggregate": "shared",
            "aggregated": "shared",
        }
        if raw not in aliases:
            raise ValueError(
                "history_mode must be 'per_user' or 'shared' "
                "(aliases: global, all_users)."
            )
        return aliases[raw]

    def _normalize_history_rotation(self, rotation: Optional[str]) -> str:
        raw = "message_count" if rotation is None else str(rotation).strip().lower().replace("-", "_")
        aliases = {
            "message_count": "message_count",
            "messages": "message_count",
            "count": "message_count",
            "max_messages": "message_count",
            "time_period": "time_period",
            "period": "time_period",
            "time": "time_period",
            "age": "time_period",
            "both": "both",
            "either": "both",
        }
        if raw not in aliases:
            raise ValueError(
                "history_rotation must be 'message_count', 'time_period', or 'both'."
            )
        return aliases[raw]

    def _parse_history_period_seconds(
        self,
        period: Optional[Union[str, int, float, timedelta]]
    ) -> float:
        if period is None:
            return 7 * 24 * 60 * 60
        if isinstance(period, timedelta):
            seconds = period.total_seconds()
        elif isinstance(period, (int, float)):
            seconds = float(period)
        elif isinstance(period, str):
            text = period.strip().lower()
            unit_aliases = {
                "s": 1,
                "sec": 1,
                "secs": 1,
                "second": 1,
                "seconds": 1,
                "m": 60,
                "min": 60,
                "mins": 60,
                "minute": 60,
                "minutes": 60,
                "h": 60 * 60,
                "hr": 60 * 60,
                "hrs": 60 * 60,
                "hour": 60 * 60,
                "hours": 60 * 60,
                "d": 24 * 60 * 60,
                "day": 24 * 60 * 60,
                "days": 24 * 60 * 60,
                "w": 7 * 24 * 60 * 60,
                "week": 7 * 24 * 60 * 60,
                "weeks": 7 * 24 * 60 * 60,
            }
            if text in unit_aliases:
                seconds = unit_aliases[text]
            else:
                match = re.fullmatch(
                    r"([0-9]+(?:\.[0-9]+)?)\s*([a-z]+)",
                    text,
                )
                if not match or match.group(2) not in unit_aliases:
                    raise ValueError(
                        "history_period must be seconds or a value like '1w', "
                        "'7 days', or '12 hours'."
                    )
                seconds = float(match.group(1)) * unit_aliases[match.group(2)]
        else:
            raise ValueError("history_period must be a string, number, or timedelta.")

        if seconds <= 0:
            raise ValueError("history_period must be greater than zero.")
        return float(seconds)

    def _configure_history_storage(
        self,
        *,
        mode: Optional[str] = None,
        rotation: Optional[str] = None,
        max_messages: Optional[int] = None,
        period: Optional[Union[str, int, float, timedelta]] = None,
        compression: Optional[bool] = None,
        provider_metadata: Optional[str] = None
    ) -> None:
        self.history_mode = self._normalize_history_mode(mode)
        self.history_compression = self._parse_history_compression(
            compression if compression is not None else getattr(self, "history_compression", False)
        )
        self.history_provider_metadata = self._normalize_history_provider_metadata(
            provider_metadata if provider_metadata is not None
            else getattr(self, "history_provider_metadata", "full")
        )
        self.history_rotation = self._normalize_history_rotation(rotation)

        try:
            parsed_max = int(max_messages if max_messages is not None else 1000)
        except (TypeError, ValueError) as exc:
            raise ValueError("history_max_messages must be an integer.") from exc
        if parsed_max <= 0:
            raise ValueError("history_max_messages must be greater than zero.")
        self.history_max_messages = parsed_max

        self.history_period_seconds = self._parse_history_period_seconds(
            period if period is not None else "1w"
        )
        self.history_period = period if period is not None else "1w"

    def _history_mode_is_shared(self) -> bool:
        return getattr(self, "history_mode", "per_user") == "shared"

    @staticmethod
    def _parse_history_compression(value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.strip().lower() in {"true", "1", "yes", "on"}:
            return True
        if isinstance(value, str) and value.strip().lower() in {"false", "0", "no", "off", ""}:
            return False
        if isinstance(value, int):
            return bool(value)
        raise ValueError("history_compression must be true or false.")

    @staticmethod
    def _normalize_history_provider_metadata(value: Any) -> str:
        normalized = str(value or "full").strip().lower()
        if normalized not in {"full", "compact"}:
            raise ValueError("history_provider_metadata must be 'full' or 'compact'.")
        return normalized

    def _encode_history_content(self, content: Any) -> Any:
        """What is stored in message_history.content: the text, or with history_compression on,
        the text compressed with zlib (a BLOB) when that is smaller. Readers tell them apart by type."""
        if isinstance(content, str) and getattr(self, "history_compression", False):
            packed = zlib.compress(content.encode("utf-8"), 6)
            if len(packed) < len(content.encode("utf-8")):
                return packed
        return content

    @staticmethod
    def _decode_history_content(content: Any) -> Any:
        return decode_history_content(content)

    @staticmethod
    def _compact_provider_entry(entry: Any) -> Any:
        # The raw provider response and the answer text (already in the block's content) are what
        # make agent rows large; the rest (provider, model, status, request id, tokens, errors) stays.
        if not isinstance(entry, dict):
            return entry
        out = {k: v for k, v in entry.items() if k not in ("raw_response", "content")}
        usage = out.get("usage")
        if isinstance(usage, dict) and "raw" in usage:
            out["usage"] = {k: v for k, v in usage.items() if k != "raw"}
        return out

    def _output_for_history(self, output_value: Any) -> Any:
        """The copy of an agent's output that is saved to history. With
        history_provider_metadata='compact' the provider metadata loses the raw response; the
        output itself, which the automation keeps using, is not modified."""
        if getattr(self, "history_provider_metadata", "full") != "compact" or not isinstance(output_value, list):
            return output_value
        compacted = []
        for blk in output_value:
            md = blk.get("metadata") if isinstance(blk, dict) else None
            if isinstance(md, dict) and ("provider_response" in md or "provider_attempts" in md):
                md = dict(md)
                if isinstance(md.get("provider_response"), dict):
                    md["provider_response"] = self._compact_provider_entry(md["provider_response"])
                if isinstance(md.get("provider_attempts"), list):
                    md["provider_attempts"] = [self._compact_provider_entry(a) for a in md["provider_attempts"]]
                blk = dict(blk)
                blk["metadata"] = md
            compacted.append(blk)
        return compacted

    def _history_now_iso(self) -> str:
        tz = getattr(self, "timezone", timezone.utc)
        if isinstance(tz, str):
            try:
                tz = ZoneInfo(tz)
            except Exception:
                tz = timezone.utc
        return datetime.now(tz).isoformat()

    def _parse_history_datetime(self, value: Optional[str]) -> Optional[datetime]:
        if not value:
            return None
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            return None
        if parsed.tzinfo is None:
            tz = getattr(self, "timezone", timezone.utc)
            if isinstance(tz, str):
                try:
                    tz = ZoneInfo(tz)
                except Exception:
                    tz = timezone.utc
            parsed = parsed.replace(tzinfo=tz)
        return parsed

    def _shared_history_db_name(self, sequence: int) -> str:
        return f"{self._shared_history_prefix}_{sequence:06d}.sqlite"

    def _shared_history_db_path(self, sequence: int) -> str:
        return os.path.join(self.history_folder, self._shared_history_db_name(sequence))

    def _shared_history_db_key(self, db_path: str) -> str:
        return f"shared:{os.path.abspath(db_path)}"

    def _shared_history_sequence(self, db_path: str) -> Optional[int]:
        match = re.fullmatch(
            rf"{re.escape(self._shared_history_prefix)}_(\d+)\.sqlite",
            os.path.basename(db_path),
        )
        if not match:
            return None
        return int(match.group(1))

    def _list_shared_history_db_paths(self) -> List[str]:
        if not os.path.isdir(self.history_folder):
            return []
        paths = []
        for fname in os.listdir(self.history_folder):
            db_path = os.path.join(self.history_folder, fname)
            sequence = self._shared_history_sequence(db_path)
            if sequence is not None:
                paths.append((sequence, db_path))
        return [db_path for _, db_path in sorted(paths)]

    # -------------------------
    # Which users each shared-history file holds
    # -------------------------
    # Reading a user's history used to open and scan every shared file, several times per
    # automation step, so turns got slower as files piled up. The index lets readers skip the files
    # a user is not in. An entry is trusted while the file keeps the inode, size and mtime it had
    # when it was read; anything else (maws downloading a newer copy, a checkpoint) makes it read
    # again. This manager's own writes update it directly, since rows in the write-ahead log leave
    # the main file untouched. Building and updating happen under _shared_history_lock, which every
    # shared-history write holds, so no row can be written between reading a file and indexing it.
    @staticmethod
    def _history_file_state(db_path: str) -> Optional[tuple]:
        try:
            stat = os.stat(db_path)
        except OSError:
            return None
        return (stat.st_ino, stat.st_size, stat.st_mtime_ns)

    def _read_shared_history_users(self, db_path: str) -> Optional[set]:
        pooled = getattr(self, "_db_pool", {}).get(self._shared_history_db_key(db_path))
        conn = pooled if pooled is not None else sqlite3.connect(db_path, check_same_thread=False)
        try:
            with self._conn_lock(conn):
                cur = conn.cursor()
                cur.execute("SELECT DISTINCT user_id FROM message_history")
                return {str(row[0]) for row in cur.fetchall()}
        except sqlite3.OperationalError:
            # No message_history table or no user_id column yet: it cannot be told who is in it.
            return None
        finally:
            if pooled is None:
                conn.close()

    def _shared_history_users_in(self, db_path: str) -> Optional[set]:
        """User ids with rows in a shared-history file, or None when that cannot be told."""
        key = os.path.abspath(db_path)
        with self._shared_history_lock:
            index = getattr(self, "_shared_history_user_index", None)
            if index is None:
                index = self._shared_history_user_index = {}
            state = self._history_file_state(db_path)
            if state is None:
                index.pop(key, None)
                return set()
            entry = index.get(key)
            if entry is not None and entry[0] == state:
                return entry[1]
            users = self._read_shared_history_users(db_path)
            # The state from before the read: if the file changed meanwhile, the next lookup reads it again.
            index[key] = (state, users)
            return users

    def _shared_history_db_paths_for_user(self, user_id: Any) -> List[str]:
        uid = str(user_id)
        paths = []
        for db_path in self._list_shared_history_db_paths():
            users = self._shared_history_users_in(db_path)
            if users is None or uid in users:
                paths.append(db_path)
        return paths

    def _note_shared_history_user(self, db_path: str, user_id: str) -> None:
        with self._shared_history_lock:
            entry = getattr(self, "_shared_history_user_index", {}).get(os.path.abspath(db_path))
            if entry is not None and entry[1] is not None:
                entry[1].add(str(user_id))

    def _forget_shared_history_users(self, db_path: Optional[str] = None) -> None:
        with self._shared_history_lock:
            index = getattr(self, "_shared_history_user_index", None)
            if not index:
                return
            if db_path is None:
                index.clear()
            else:
                index.pop(os.path.abspath(db_path), None)

    def _connect_history_db(self, db_path: str, pool_key: str) -> sqlite3.Connection:
        if not hasattr(self, "_db_pool"):
            self._db_pool = {}
        if not hasattr(self, "_db_locks"):
            self._db_locks = {}
        if pool_key in self._db_pool:
            return self._db_pool[pool_key]

        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        conn = sqlite3.connect(db_path, check_same_thread=False)
        self._migrate_history_schema(conn)

        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
        except Exception:
            pass
        self._db_pool[pool_key] = conn
        lock = self._db_locks.setdefault(pool_key, threading.RLock())
        if not hasattr(self, "_conn_locks"):
            self._conn_locks = {}
        self._conn_locks[conn] = lock
        return conn

    def _conn_lock(self, conn):
        # Pooled connections are shared by every thread serving that user (concurrent requests,
        # parallel automation steps). sqlite3 shares prepared statements between cursors of one
        # connection, so concurrent queries can cut each other's results short: every use of a
        # pooled connection holds its lock. Private read connections need none.
        lock = getattr(self, "_conn_locks", {}).get(conn)
        return lock if lock is not None else contextlib.nullcontext()

    def _get_latest_shared_history_db_path(self) -> str:
        paths = self._list_shared_history_db_paths()
        if paths:
            return paths[-1]
        return self._shared_history_db_path(1)

    def _history_metadata_value(self, conn: sqlite3.Connection, key: str) -> Optional[str]:
        try:
            cur = conn.cursor()
            cur.execute("SELECT value FROM history_metadata WHERE key = ?", (key,))
            row = cur.fetchone()
            return row[0] if row else None
        except sqlite3.OperationalError:
            return None

    def _set_history_metadata(self, conn: sqlite3.Connection, key: str, value: str) -> None:
        # INSERT OR REPLACE instead of UPSERT: AWS Lambda's python3.9 runtime ships SQLite 3.7.17,
        # and UPSERT needs 3.24+. Equivalent here because key is the primary key of a 2-column table.
        cur = conn.cursor()
        cur.execute(
            "INSERT OR REPLACE INTO history_metadata (key, value) VALUES (?, ?)",
            (key, value),
        )
        conn.commit()

    def _open_history_db_for_read(self, db_path: str):
        if self._history_mode_is_shared():
            key = self._shared_history_db_key(db_path)
        else:
            key = os.path.splitext(os.path.basename(db_path))[0]

        conn = self._db_pool.get(key) if hasattr(self, "_db_pool") else None
        if conn is not None:
            return conn, False

        conn = sqlite3.connect(db_path, check_same_thread=False)
        self._migrate_history_schema(conn)
        return conn, True

    def _shared_history_db_should_rotate(self, db_path: str, timestamp: str) -> bool:
        if not os.path.exists(db_path):
            return False

        conn, should_close = self._open_history_db_for_read(db_path)
        try:
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) FROM message_history")
            count = int(cur.fetchone()[0] or 0)
            if count <= 0:
                return False

            if self._history_metadata_value(conn, "closed_at"):
                return True

            if self.history_rotation in {"message_count", "both"}:
                if count >= self.history_max_messages:
                    return True

            if self.history_rotation in {"time_period", "both"}:
                created_at = self._history_metadata_value(conn, "created_at")
                created_dt = self._parse_history_datetime(created_at)
                current_dt = self._parse_history_datetime(timestamp)
                if created_dt is not None and current_dt is not None:
                    elapsed = (current_dt - created_dt).total_seconds()
                    if elapsed >= self.history_period_seconds:
                        return True
            return False
        finally:
            if should_close:
                conn.close()

    def _mark_shared_history_db_closed(self, db_path: str, timestamp: str) -> None:
        if not os.path.exists(db_path):
            return
        conn, should_close = self._open_history_db_for_read(db_path)
        try:
            self._set_history_metadata(conn, "closed_at", timestamp)
        finally:
            if should_close:
                conn.close()
        self._mark_shared_history_dirty(db_path)

    def _get_shared_history_db_path_for_write(self, timestamp: str) -> str:
        latest_path = self._get_latest_shared_history_db_path()
        if self._shared_history_db_should_rotate(latest_path, timestamp):
            self._mark_shared_history_db_closed(latest_path, timestamp)
            latest_sequence = self._shared_history_sequence(latest_path) or 0
            return self._shared_history_db_path(latest_sequence + 1)
        return latest_path

    def _ensure_shared_history_db(
        self,
        *,
        for_write: bool = False,
        timestamp: Optional[str] = None
    ) -> sqlite3.Connection:
        if for_write:
            db_path = self._get_shared_history_db_path_for_write(
                timestamp or self._history_now_iso()
            )
        else:
            db_path = self._get_latest_shared_history_db_path()
        return self._connect_history_db(db_path, self._shared_history_db_key(db_path))

    def _max_msg_number_for_user(
        self,
        user_id: str,
        *,
        current_path: Optional[str] = None,
        current_conn: Optional[sqlite3.Connection] = None
    ) -> int:
        if not self._history_mode_is_shared():
            conn = current_conn
            if conn is None:
                conn = self._ensure_user_db(user_id)
            with self._conn_lock(conn):
                cur = conn.cursor()
                cur.execute("SELECT COALESCE(MAX(msg_number), 0) FROM message_history")
                return int(cur.fetchone()[0] or 0)

        max_num = 0
        for db_path in self._shared_history_db_paths_for_user(user_id):
            if current_path and os.path.abspath(db_path) == os.path.abspath(current_path):
                conn = current_conn
                should_close = False
            else:
                conn, should_close = self._open_history_db_for_read(db_path)
            try:
                cur = conn.cursor()
                try:
                    cur.execute(
                        "SELECT COALESCE(MAX(msg_number), 0) FROM message_history WHERE user_id = ?",
                        (str(user_id),),
                    )
                except sqlite3.OperationalError:
                    cur.execute("SELECT COALESCE(MAX(msg_number), 0) FROM message_history")
                max_num = max(max_num, int(cur.fetchone()[0] or 0))
            finally:
                if should_close:
                    conn.close()
        return max_num

    def _get_db_path_for_user(self, user_id: str) -> str:
        return os.path.join(self.history_folder, f"{self._safe_user_id(user_id)}.sqlite")

    def _safe_user_id(self, user_id: Any) -> str:
        return safe_path_component(user_id)

    def _ensure_user_db(self, user_id: str) -> sqlite3.Connection:
        if self._history_mode_is_shared():
            return self._ensure_shared_history_db()

        user_id = str(user_id)
        db_path = self._get_db_path_for_user(user_id)
        return self._connect_history_db(db_path, user_id)
    
    def _active_user_id(self) -> Optional[str]:
        if hasattr(self, "_tls") and getattr(self._tls, "current_user_id", None):
            return self._tls.current_user_id
        return None


    def export_history(self, user_id: str) -> bytes:
        user_id = str(user_id)
        if self._history_mode_is_shared():
            return self._export_shared_user_history(user_id)

        db_path = self._get_db_path_for_user(user_id)

        if hasattr(self, "_db_pool") and user_id in self._db_pool:
            conn = self._db_pool[user_id]
            try:
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            except Exception as e:
                logger.warning(f"Could not checkpoint database for user {user_id} before export: {e}")

            with open(db_path, "rb") as f:
                return f.read()
        if os.path.exists(db_path):
            with open(db_path, "rb") as f:
                return f.read()
        return b""
    
    def import_history(self, user_id: str, sqlite_bytes: bytes):
        user_id = str(user_id)
        if self._history_mode_is_shared():
            self._import_shared_user_history(user_id, sqlite_bytes)
            return

        if hasattr(self, "_db_pool") and user_id in self._db_pool:
            try:
                self._db_pool[user_id].close()
            except Exception as e:
                logger.warning(f"Error closing existing connection for user {user_id} before import: {e}")
            getattr(self, "_conn_locks", {}).pop(self._db_pool[user_id], None)
            del self._db_pool[user_id]
            self._db_generation = getattr(self, "_db_generation", 0) + 1

        if hasattr(self, "_tls") and getattr(self._tls, "current_user_id", None) == user_id:
            if hasattr(self._tls, "db_conn") and self._tls.db_conn is not None:
                try:
                    self._tls.db_conn.close()
                except Exception: pass
            self._tls.db_conn = None
                    
        db_path = self._get_db_path_for_user(user_id)
        # A leftover write-ahead log belongs to the old database; SQLite would replay it onto
        # the imported one.
        for suffix in ("-wal", "-shm"):
            if os.path.exists(db_path + suffix):
                os.remove(db_path + suffix)
        with open(db_path, "wb") as f:
            f.write(sqlite_bytes)

    def _export_shared_user_history(self, user_id: str) -> bytes:
        rows = self._get_all_messages(
            None,
            include_model=True,
            user_id=user_id,
            include_user_id=True,
        )
        if not rows:
            return b""

        tmp_path = None
        conn = None
        try:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".sqlite")
            tmp_path = tmp.name
            tmp.close()
            conn = sqlite3.connect(tmp_path)
            self._migrate_history_schema(conn)
            cur = conn.cursor()
            for role, content, msg_number, msg_type, model, timestamp, row_user_id in rows:
                cur.execute(
                    """
                    INSERT INTO message_history
                        (user_id, msg_number, role, content, type, model, timestamp)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (row_user_id or user_id, msg_number, role, content, msg_type, model, timestamp),
                )
            conn.commit()
            conn.close()
            conn = None
            with open(tmp_path, "rb") as fp:
                return fp.read()
        finally:
            if conn is not None:
                conn.close()
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    def _read_history_rows_from_bytes(self, sqlite_bytes: bytes) -> List[Dict[str, Any]]:
        if not sqlite_bytes:
            return []

        tmp_path = None
        conn = None
        try:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".sqlite")
            tmp_path = tmp.name
            tmp.write(sqlite_bytes)
            tmp.flush()
            tmp.close()

            conn = sqlite3.connect(tmp_path)
            cur = conn.cursor()
            cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='message_history';")
            if not cur.fetchone():
                return []

            cur.execute("PRAGMA table_info(message_history)")
            columns = {row[1] for row in cur.fetchall()}
            select_exprs = [
                "msg_number" if "msg_number" in columns else "id AS msg_number",
                "role" if "role" in columns else "'user' AS role",
                "content" if "content" in columns else "'' AS content",
                "type" if "type" in columns else "'user' AS type",
                "timestamp" if "timestamp" in columns else "NULL AS timestamp",
                "model" if "model" in columns else "NULL AS model",
                "user_id" if "user_id" in columns else "NULL AS user_id",
            ]
            order_expr = "msg_number ASC"
            if "id" in columns:
                order_expr += ", id ASC"
            cur.execute(
                f"SELECT {', '.join(select_exprs)} FROM message_history ORDER BY {order_expr}"
            )
            rows = []
            for msg_number, role, content, msg_type, timestamp, model, row_user_id in cur.fetchall():
                rows.append({
                    "msg_number": msg_number,
                    "role": role,
                    "content": decode_history_content(content),
                    "type": msg_type,
                    "timestamp": timestamp,
                    "model": model,
                    "user_id": row_user_id,
                })
            return rows
        finally:
            if conn is not None:
                conn.close()
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    def _insert_shared_history_row(
        self,
        *,
        user_id: str,
        msg_number: int,
        role: str,
        content: str,
        msg_type: str,
        model: Optional[str],
        timestamp: Optional[str],
    ) -> None:
        timestamp = timestamp or self._history_now_iso()
        with self._shared_history_lock:
            db_path = self._get_shared_history_db_path_for_write(timestamp)
            conn = self._connect_history_db(db_path, self._shared_history_db_key(db_path))
            if hasattr(self, "_tls"):
                self._tls.db_conn = conn
            lock = self._db_locks.get(self._shared_history_db_key(db_path), self._shared_history_lock)
            with lock:
                cur = conn.cursor()
                try:
                    cur.execute("BEGIN IMMEDIATE")
                    cur.execute(
                        """
                        INSERT INTO message_history
                            (user_id, msg_number, role, content, type, model, timestamp)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            str(user_id), msg_number, role, self._encode_history_content(content),
                            msg_type, model, timestamp,
                        ),
                    )
                    conn.commit()
                except Exception:
                    conn.rollback()
                    raise
            self._mark_shared_history_dirty(db_path)
            self._note_shared_history_user(db_path, str(user_id))
            self._record_shared_history_write("insert", {
                "user_id": str(user_id),
                "msg_number": msg_number,
                "role": role,
                "content": content,
                "msg_type": msg_type,
                "model": model,
                "timestamp": timestamp,
            })

    # -------------------------
    # Shared-history write journal
    # -------------------------
    # maws keeps the shared-history files in S3 and runs workers for different users at the same
    # time. Each worker records here what its job wrote. When another worker uploaded the same file
    # first, maws downloads that newer version and replays the journal onto it instead of
    # overwriting it. Only the job's own user is written, and that user's jobs never run at the
    # same time, so the replay never conflicts with what the other worker wrote.
    def start_shared_history_journal(self) -> None:
        """Start recording shared-history writes (rows inserted and users cleared)."""
        with self._shared_history_lock:
            self._shared_history_journal = []

    def take_shared_history_journal(self) -> Optional[List[tuple]]:
        """Stop recording and return what was recorded, or None if nothing was being recorded."""
        with self._shared_history_lock:
            journal = getattr(self, "_shared_history_journal", None)
            self._shared_history_journal = None
            return journal

    def _mark_shared_history_dirty(self, db_path: str) -> None:
        with self._shared_history_lock:
            if not hasattr(self, "_shared_history_dirty"):
                self._shared_history_dirty = set()
            self._shared_history_dirty.add(os.path.abspath(db_path))

    def shared_history_dirty_paths(self) -> set:
        """Absolute paths of the shared-history files written and not yet marked as synced.

        maws treats these files as changed whatever their size and modification time say: a
        write right after a download can leave both unchanged (same page count, same coarse
        timestamp), and the write would otherwise never be uploaded.
        """
        with self._shared_history_lock:
            return set(getattr(self, "_shared_history_dirty", set()))

    def mark_shared_history_synced(self, paths) -> None:
        """Forget ``paths`` as written: their local copy now matches S3."""
        with self._shared_history_lock:
            dirty = getattr(self, "_shared_history_dirty", set())
            for path in paths:
                dirty.discard(os.path.abspath(path))

    def _record_shared_history_write(self, op: str, data: Dict[str, Any]) -> None:
        with self._shared_history_lock:
            journal = getattr(self, "_shared_history_journal", None)
            if journal is not None:
                journal.append((op, dict(data)))

    def replay_shared_history_journal(self, journal: Optional[List[tuple]]) -> int:
        """
        Apply a journal from take_shared_history_journal() to the local shared-history files.

        Idempotent: a row already present (same user, msg_number and timestamp, for instance because
        the file holding it was uploaded before another one conflicted) is not inserted again.
        Returns how many operations changed something.
        """
        applied = 0
        with self._shared_history_lock:
            recording = getattr(self, "_shared_history_journal", None)
            self._shared_history_journal = None  # replaying must not record the writes again
            try:
                for op, data in journal or []:
                    if op == "insert":
                        if self._shared_history_row_exists(data["user_id"], data["msg_number"], data["timestamp"]):
                            continue
                        self._insert_shared_history_row(**data)
                        applied += 1
                    elif op == "clear":
                        self._delete_shared_user_rows(data["user_id"])
                        applied += 1
                    else:
                        raise ValueError(f"Unknown shared-history journal operation: {op!r}")
            finally:
                self._shared_history_journal = recording
        return applied

    def _shared_history_row_exists(self, user_id: str, msg_number: int, timestamp: Optional[str]) -> bool:
        for db_path in self._shared_history_db_paths_for_user(user_id):
            conn, should_close = self._open_history_db_for_read(db_path)
            try:
                with self._conn_lock(conn):
                    cur = conn.cursor()
                    cur.execute(
                        "SELECT 1 FROM message_history WHERE user_id = ? AND msg_number = ? AND timestamp IS ? LIMIT 1",
                        (str(user_id), msg_number, timestamp),
                    )
                    if cur.fetchone():
                        return True
            finally:
                if should_close:
                    conn.close()
        return False

    @_scoped_to_user_id
    def _import_shared_user_history(self, user_id: str, sqlite_bytes: bytes) -> None:
        self.clear_message_history(user_id)
        if not sqlite_bytes:
            return

        rows = self._read_history_rows_from_bytes(sqlite_bytes)
        for row in rows:
            self._insert_shared_history_row(
                user_id=user_id,
                msg_number=int(row["msg_number"] or 0),
                role=str(row["role"] or "user"),
                content=str(row["content"] or ""),
                msg_type=str(row["type"] or "user"),
                model=row.get("model"),
                timestamp=row.get("timestamp"),
            )


    def _create_table(self, conn: sqlite3.Connection):
        cur = conn.cursor()
        user_id_column = "user_id TEXT NOT NULL DEFAULT ''," if self._history_mode_is_shared() else ""
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS message_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                {user_id_column}
                msg_number INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                type TEXT NOT NULL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                model TEXT
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS history_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
        """)
        conn.commit()

    def _migrate_history_schema(self, conn: sqlite3.Connection):
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='message_history';")
        if not cur.fetchone():
            self._create_table(conn)

        cur.execute("PRAGMA table_info(message_history)")
        columns = {row[1] for row in cur.fetchall()}
        migrations = []
        if "msg_number" not in columns:
            migrations.append("ALTER TABLE message_history ADD COLUMN msg_number INTEGER")
        if "role" not in columns:
            migrations.append("ALTER TABLE message_history ADD COLUMN role TEXT NOT NULL DEFAULT 'user'")
        if "content" not in columns:
            migrations.append("ALTER TABLE message_history ADD COLUMN content TEXT NOT NULL DEFAULT ''")
        if "type" not in columns:
            migrations.append("ALTER TABLE message_history ADD COLUMN type TEXT NOT NULL DEFAULT 'user'")
        if "timestamp" not in columns:
            migrations.append("ALTER TABLE message_history ADD COLUMN timestamp DATETIME")
        if "model" not in columns:
            migrations.append("ALTER TABLE message_history ADD COLUMN model TEXT")
        if self._history_mode_is_shared() and "user_id" not in columns:
            migrations.append("ALTER TABLE message_history ADD COLUMN user_id TEXT NOT NULL DEFAULT ''")

        for statement in migrations:
            cur.execute(statement)

        if "msg_number" not in columns:
            cur.execute("UPDATE message_history SET msg_number = id WHERE msg_number IS NULL")
        if "timestamp" not in columns:
            cur.execute(
                "UPDATE message_history SET timestamp = ? WHERE timestamp IS NULL",
                (self._history_now_iso(),)
            )

        cur.execute("""
            CREATE TABLE IF NOT EXISTS history_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
        """)
        cur.execute("SELECT value FROM history_metadata WHERE key = 'created_at'")
        if not cur.fetchone():
            cur.execute("SELECT MIN(timestamp) FROM message_history")
            first_timestamp = cur.fetchone()[0]
            cur.execute(
                "INSERT INTO history_metadata (key, value) VALUES ('created_at', ?)",
                (first_timestamp or self._history_now_iso(),),
            )

        # Setting user_version is a write even when the value does not change, and this runs every
        # time a history file is opened: reading a file must not modify it (maws uploads changed files).
        cur.execute("PRAGMA user_version")
        if cur.fetchone()[0] != 1:
            cur.execute("PRAGMA user_version = 1")
        conn.commit()

    def has_new_updates(self) -> bool:
        if self._history_mode_is_shared():
            uid = self._active_user_id()
            latest_timestamp = None
            if uid is not None:
                for db_path in self._shared_history_db_paths_for_user(uid):
                    conn, should_close = self._open_history_db_for_read(db_path)
                    try:
                        with self._conn_lock(conn):
                            cur = conn.cursor()
                            cur.execute(
                                "SELECT MAX(timestamp) FROM message_history WHERE user_id = ?",
                                (str(uid),),
                            )
                            row_timestamp = cur.fetchone()[0]
                        if row_timestamp and (latest_timestamp is None or row_timestamp > latest_timestamp):
                            latest_timestamp = row_timestamp
                    finally:
                        if should_close:
                            conn.close()
        else:
            db_conn = self._get_user_db()
            with self._conn_lock(db_conn):
                cur = db_conn.cursor()
                cur.execute("SELECT MAX(timestamp) FROM message_history")
                latest_timestamp = cur.fetchone()[0]

        if latest_timestamp != self._last_known_update:
            self._last_known_update = latest_timestamp
            return True
        return False
    

    def set_current_user(self, user_id: str):
        user_id = str(user_id)

        if not hasattr(self, "_tls"):
            self._tls = threading.local()

        self._tls.current_user_id = user_id
        self._tls.db_conn         = self._ensure_user_db(user_id)
        self._tls.db_generation   = getattr(self, "_db_generation", 0)


    @contextlib.contextmanager
    def _user_scope(self, user_id: Optional[str]):
        # A user_id argument applies to one call only. Leaving it as the thread's current user
        # would make the next request served by a reused thread (web servers, thread pools)
        # read and write this user's history.
        if user_id is None:
            yield
            return
        if not hasattr(self, "_tls"):
            self._tls = threading.local()
        previous_user = getattr(self._tls, "current_user_id", None)
        self.set_current_user(user_id)
        try:
            yield
        finally:
            if previous_user is not None:
                self.set_current_user(previous_user)
            else:
                self._tls.current_user_id = None
                self._tls.db_conn = None

    def ensure_user(self, user_id: Optional[str] = None) -> None:
        if user_id:
            self.set_current_user(user_id)
            return
        if not hasattr(self, "_tls"):
            self._tls = threading.local()
        if getattr(self._tls, "current_user_id", None) is None:
            new_user = str(uuid.uuid4())
            self.set_current_user(new_user)


    def _get_user_db(self) -> sqlite3.Connection:
        if not hasattr(self, "_tls"):
            self._tls = threading.local()
        conn = getattr(self._tls, "db_conn", None)
        if conn is not None and getattr(self._tls, "db_generation", None) == getattr(self, "_db_generation", 0):
            return conn
        current_user = getattr(self._tls, "current_user_id", None)
        if current_user is not None:
            # The pool was reset by another thread since this thread connected.
            self.set_current_user(current_user)
            return self._tls.db_conn

        self.ensure_user()
        return self._tls.db_conn


    def _get_next_msg_number(self, conn: sqlite3.Connection) -> int:
        if self._history_mode_is_shared():
            uid = self._active_user_id()
            if uid is None:
                self.ensure_user()
                uid = self._active_user_id()
            return self._max_msg_number_for_user(str(uid)) + 1
        cur = conn.cursor()
        cur.execute("SELECT COALESCE(MAX(msg_number), 0) FROM message_history")
        max_num = cur.fetchone()[0]
        return max_num + 1

    def _save_message(self, conn: sqlite3.Connection, role: str, content: Union[str, dict, list], type="user", model: Optional[str] = None):
        uid = self._uid()
        if uid is None:
            self.ensure_user()
            uid = self._uid()

        timestamp = datetime.now(self.timezone).isoformat()

        content = self._to_blocks(content, user_id=uid)
        if isinstance(content, (dict, list)):
            content_str = json.dumps(
                self._persist_non_json_values(content, uid),
                indent=2, ensure_ascii=False
            )
        else:
            content_str = str(content)

        if self._history_mode_is_shared():
            lock = getattr(self, "_shared_history_lock", self._db_write_lock)
        else:
            lock = self._db_locks.get(str(uid)) if uid is not None and hasattr(self, "_db_locks") else None
        lock = lock or getattr(self, "_db_write_lock", threading.RLock())

        with lock:
            if self._history_mode_is_shared():
                db_path = self._get_shared_history_db_path_for_write(timestamp)
                conn = self._connect_history_db(db_path, self._shared_history_db_key(db_path))
                if hasattr(self, "_tls"):
                    self._tls.db_conn = conn
                next_num = self._max_msg_number_for_user(
                    str(uid),
                    current_path=db_path,
                    current_conn=conn,
                ) + 1
                insert_sql = """
                    INSERT INTO message_history
                        (user_id, msg_number, role, content, type, model, timestamp)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """
                insert_params = (
                    str(uid), next_num, role, self._encode_history_content(content_str), type, model, timestamp
                )
            else:
                insert_sql = """
                    INSERT INTO message_history (msg_number, role, content, type, model, timestamp)
                    VALUES (?, ?, ?, ?, ?, ?)
                """

            with self._conn_lock(conn):
                cur = conn.cursor()
                try:
                    cur.execute("BEGIN IMMEDIATE")
                    if not self._history_mode_is_shared():
                        cur.execute("SELECT COALESCE(MAX(msg_number), 0) + 1 FROM message_history")
                        next_num = cur.fetchone()[0]
                        insert_params = (
                            next_num, role, self._encode_history_content(content_str), type, model, timestamp
                        )
                    cur.execute(insert_sql, insert_params)
                    conn.commit()
                except Exception:
                    conn.rollback()
                    raise
            if self._history_mode_is_shared():
                self._mark_shared_history_dirty(db_path)
                self._note_shared_history_user(db_path, str(uid))
                self._record_shared_history_write("insert", {
                    "user_id": str(uid),
                    "msg_number": next_num,
                    "role": role,
                    "content": content_str,
                    "msg_type": type,
                    "model": model,
                    "timestamp": timestamp,
                })
            return next_num


    @_scoped_to_user_id
    def add_message(
        self,
        role: str,
        content: Union[str, dict],
        msg_type: str = "developer",
        user_id: Optional[str] = None
    ) -> int:
        db_conn = self._get_user_db()
        return self._save_message(db_conn, role, content, msg_type)

    def _save_component_output(
        self,
        db_conn,
        component,
        output_value,
        verbose=False
    ):
        if isinstance(component, Automation):
            return

        # The model that answered travels with the output (not on the shared component instance),
        # so concurrent users and parallel automation steps each record their own.
        model_str = None
        if isinstance(component, Agent) and isinstance(output_value, list) and output_value:
            first = output_value[0] if isinstance(output_value[0], dict) else {}
            provider_response = (first.get("metadata") or {}).get("provider_response") or {}
            if provider_response.get("provider") and provider_response.get("model"):
                model_str = f"{provider_response['provider']}:{provider_response['model']}"

        if output_value is None:
            return

        save_role      = component.name
        component_type = (
            "agent"      if isinstance(component, Agent)      else
            "tool"       if isinstance(component, Tool)       else
            "process"    if isinstance(component, Process)    else
            "automation"
        )

        self._save_message(
            db_conn,
            save_role,
            self._output_for_history(output_value) if isinstance(component, Agent) else output_value,
            component_type,
            model_str
        )

        meta = self._extract_metadata_from_blocks(output_value)
        if not meta:
            return

        try:
            in_toks, out_toks, cost = self._usage_from_metadata(meta)
            entry = {
                "user":   self._active_user_id(),
                "type":   component_type,
                "id":     model_str or save_role,
                "in_toks":  in_toks,
                "out_toks": out_toks,
                "seconds": meta.get("seconds", 0),
                "cost":    cost
            }
            self._log_if_enabled(entry)
        except Exception as e:
            logger.warning(f"Could not log usage entry: {e}")
        
    def _dict_to_json_with_file_persistence(self, data: dict, user_id: str) -> str:
        data_copy = self._persist_non_json_values(data, user_id)
        return json.dumps(data_copy, indent=2, ensure_ascii=False)

    def _persist_non_json_values(self, value: Any, user_id: str) -> Any:
        if isinstance(value, dict):
            return {k: self._persist_non_json_values(v, user_id) for k, v in value.items()}

        if isinstance(value, list):
            return [self._persist_non_json_values(item, user_id) for item in value]

        if isinstance(value, (bytes, bytearray)):
            return self._store_file(value, user_id)

        if isinstance(value, (str, int, float, bool)) or value is None:
            return value

        return self._store_file(value, user_id)
    
    

    def _detect_extension(self, data: bytes, fallback=".bin") -> str:
        ext = what(None, h=data)
        if ext:
            return f".{ext}"
        if data[:3] == b"ID3":
            return ".mp3"
        if data[:4] == b"OggS":
            return ".ogg"
        return fallback

    def _store_file(self, obj: Any, user_id: str) -> str:
        user_id = str(user_id)
        files_dir = os.path.join(self.files_folder, self._safe_user_id(user_id))
        os.makedirs(files_dir, exist_ok=True)

        if isinstance(obj, str) and os.path.isfile(obj):
            ext = os.path.splitext(obj)[1] or ".bin"
            if ext.lower() == ".pkl":
                # Only objects pickled by MAS itself may be unpickled later; copied files never are.
                ext = ".bin"
            new_path = os.path.join(files_dir, f"{uuid.uuid4()}{ext}")
            shutil.copy2(obj, new_path)
            # Not cached: loading the reference reads the copy's bytes, not the source path.
            return f"file:{new_path}"

        if isinstance(obj, (bytes, bytearray)):
            ext = self._detect_extension(obj)
            new_path = os.path.join(files_dir, f"{uuid.uuid4()}{ext}")
            with open(new_path, "wb") as f:
                f.write(obj)
            self._file_cache[new_path] = bytes(obj)
            return f"file:{new_path}"

        new_path = os.path.join(files_dir, f"{uuid.uuid4()}.pkl")
        with open(new_path, "wb") as f:
            pickle.dump(obj, f)
        self._file_cache[new_path] = obj
        return f"file:{new_path}"

    def _load_files_in_dict(self, value: Any) -> Any:
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                pass

        if isinstance(value, dict):
            return {k: self._load_files_in_dict(v) for k, v in value.items()}

        if isinstance(value, list):
            return [self._load_files_in_dict(item) for item in value]

        if isinstance(value, str) and value.startswith("file:"):
            file_path = value[5:]
            if self._is_managed_file_path(file_path):
                return self._load_file(file_path)
            # Any other "file:" string is untrusted text (user input, LLM output), never a path to read.
            logger.warning(f"[Manager] Ignoring 'file:' reference outside files_folder: {file_path}")
            return value

        return value

    def _is_managed_file_path(self, file_path: str) -> bool:
        return is_path_inside(self.files_folder, file_path)

    def _load_file(self, file_path: str) -> Any:
        if not self._is_managed_file_path(file_path):
            raise ValueError(f"Refusing to load a file outside files_folder: {file_path}")

        if file_path in self._file_cache:
            return self._file_cache[file_path]

        try:
            ext = os.path.splitext(file_path)[1].lower()
            if ext == ".pkl":
                with open(file_path, "rb") as f:
                    obj = pickle.load(f)
            else:
                with open(file_path, "rb") as f:
                    obj = f.read()

            self._file_cache[file_path] = obj
            return obj
        except Exception as e:
            logger.warning(f"[Manager] Could not load file referenced in history: {file_path} ({e})")
            return f"Error: file '{os.path.basename(file_path)}' referenced in the history could not be loaded."
        

    @_scoped_to_user_id
    def add_blocks(
        self,
        content,
        *,
        role: str = "user",
        msg_type: str = "user",
        user_id: Union[str, None] = None
    ) -> int:
        self.ensure_user()
        conn = self._get_user_db()
        msg_number = self._save_message(conn, role, content, msg_type)
        return msg_number

    
    def _filter_blocks_by_fields(self, blocks, fields):
        if not fields:
            return blocks

        new_blocks = copy.deepcopy(blocks)
        for b in new_blocks:
            if b.get("type") == "text":
                raw = b["content"]

                if isinstance(raw, dict):
                    sub = {k: raw[k] for k in fields if k in raw}
                    b["content"] = sub
                    continue

                if isinstance(raw, str):
                    try:
                        obj = json.loads(raw)
                    except Exception:
                        continue
                    if isinstance(obj, dict):
                        sub = {k: obj[k] for k in fields if k in obj}
                        b["content"] = sub
        return new_blocks
    
    def _get_all_messages(
        self,
        conn: sqlite3.Connection,
        include_model = False,
        user_id: Optional[str] = None,
        include_user_id: bool = False
    ) -> List[tuple]:
        if self._history_mode_is_shared():
            uid = str(user_id) if user_id is not None else self._active_user_id()
            rows_with_order = []
            db_paths = (
                self._shared_history_db_paths_for_user(uid) if uid is not None
                else self._list_shared_history_db_paths()
            )
            for db_path in db_paths:
                sequence = self._shared_history_sequence(db_path) or 0
                read_conn, should_close = self._open_history_db_for_read(db_path)
                try:
                    with self._conn_lock(read_conn):
                        cur = read_conn.cursor()
                        where = ""
                        params = ()
                        if uid is not None:
                            where = "WHERE user_id = ?"
                            params = (str(uid),)

                        try:
                            if include_model:
                                cur.execute(
                                    "SELECT id, role, content, msg_number, type, model, timestamp, user_id "
                                    f"FROM message_history {where}",
                                    params,
                                )
                            else:
                                cur.execute(
                                    "SELECT id, role, content, msg_number, type, timestamp, user_id "
                                    f"FROM message_history {where}",
                                    params,
                                )
                        except sqlite3.OperationalError:
                            if include_model:
                                cur.execute(
                                    "SELECT id, role, content, msg_number, type, model, timestamp "
                                    "FROM message_history"
                                )
                                fetched = [
                                    (row_id, role, content, msg_number, msg_type, model, timestamp, uid)
                                    for row_id, role, content, msg_number, msg_type, model, timestamp
                                    in cur.fetchall()
                                ]
                            else:
                                cur.execute(
                                    "SELECT id, role, content, msg_number, type, timestamp "
                                    "FROM message_history"
                                )
                                fetched = [
                                    (row_id, role, content, msg_number, msg_type, timestamp, uid)
                                    for row_id, role, content, msg_number, msg_type, timestamp
                                    in cur.fetchall()
                                ]
                        else:
                            fetched = cur.fetchall()

                        for row in fetched:
                            row_id = row[0]
                            row = (row[0], row[1], decode_history_content(row[2])) + tuple(row[3:])
                            if include_model:
                                _, role, content, msg_number, msg_type, model, timestamp, row_user_id = row
                                payload = (role, content, msg_number, msg_type, model, timestamp)
                            else:
                                _, role, content, msg_number, msg_type, timestamp, row_user_id = row
                                payload = (role, content, msg_number, msg_type, timestamp)
                            if include_user_id:
                                payload = payload + (row_user_id,)
                            rows_with_order.append((int(msg_number or 0), sequence, int(row_id or 0), payload))
                finally:
                    if should_close:
                        read_conn.close()

            rows_with_order.sort(key=lambda item: (item[0], item[1], item[2]))
            return [payload for _, _, _, payload in rows_with_order]

        with self._conn_lock(conn):
            cur = conn.cursor()
            if include_model:
                cur.execute("SELECT role, content, msg_number, type, model, timestamp FROM message_history ORDER BY msg_number ASC")
            else:
                cur.execute("SELECT role, content, msg_number, type, timestamp FROM message_history ORDER BY msg_number ASC")
            return [
                (row[0], decode_history_content(row[1])) + tuple(row[2:])
                for row in cur.fetchall()
            ]

    @_scoped_to_user_id
    def show_history(self, user_id: Optional[str] = None, message_char_limit: int = 2000):
        if self._uid() is None:
            logger.info("=== Message History: no active user selected ===")
            logger.info("Pass a user_id to show_history(user_id) or call set_current_user(user_id) first.")
            logger.info("============================================\n")
            return

        conn = self._get_user_db()
        rows = self._get_all_messages(conn, include_model = True, user_id=self._uid())
        logger.info(f"=== Message History for user [{self._uid()}] ===")
        for i, (role, content, msg_number, msg_type, model, timestamp) in enumerate(rows, start=1):
            model_str = f" ({model})" if model else ""
            role_str = f"{msg_number}. {msg_type} - {role}{model_str}" if role != "user" else f"{msg_number}. {role}{model_str}"
            if len(content) > message_char_limit:
                content = content[:message_char_limit] + "...\nMessage too long to show in history."
            logger.info(f"{role_str}: {content}")
        logger.info("============================================\n")

    @_scoped_to_user_id
    def get_messages(self, user_id: Optional[str] = None) -> List[Dict[str, str]]:
        if self._uid() is None:
            return []

        conn = self._get_user_db()
        include_user_id = self._history_mode_is_shared()
        rows = self._get_all_messages(
            conn,
            include_model=True,
            user_id=self._uid(),
            include_user_id=include_user_id,
        )

        messages = []
        for row in rows:
            if include_user_id:
                role, content, msg_number, msg_type, model, timestamp, row_user_id = row
            else:
                role, content, msg_number, msg_type, model, timestamp = row
                row_user_id = self._uid()

            if isinstance(content, str):
                try:
                    content_data = json.loads(content)
                except json.JSONDecodeError:
                    content_data = content
            else:
                content_data = content

            message = {
                "source": role,
                "message": content_data,
                "msg_number": msg_number,
                "type": msg_type,
                "model": model,
                "timestamp": timestamp
            }
            if include_user_id:
                message["user_id"] = row_user_id
            messages.append(message)

        return messages

    def _get_last_message_content(self, user_id: Optional[str] = None) -> Optional[str]:
        uid = str(user_id) if user_id is not None else self._active_user_id()
        if self._history_mode_is_shared():
            rows = self._get_all_messages(
                None,
                include_model=False,
                user_id=uid,
            )
            return rows[-1][1] if rows else None

        conn = self._get_user_db()
        with self._conn_lock(conn):
            cur = conn.cursor()
            cur.execute("SELECT content FROM message_history ORDER BY id DESC LIMIT 1")
            row = cur.fetchone()
        return decode_history_content(row[0]) if row else None
    
    def _extract_metadata_from_blocks(self, content):
        if isinstance(content, dict):
            return content.get("metadata", {})

        if isinstance(content, list):
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                if "metadata" in blk:
                    return blk["metadata"]

                if blk.get("type") == "text":
                    raw = blk.get("content")
                    if isinstance(raw, dict) and "metadata" in raw:
                        return raw["metadata"]
                    if isinstance(raw, str):
                        try:
                            obj = json.loads(raw)
                            if isinstance(obj, dict) and "metadata" in obj:
                                return obj["metadata"]
                        except json.JSONDecodeError:
                            pass
        return {}
    
    def _usage_from_metadata(self, metadata: Dict[str, Any]):
        # Token counts are copied into the block metadata only with return_token_count=True, but
        # every agent message keeps the provider's usage report: fall back to it so usage logs and
        # stats are right either way.
        in_toks = metadata.get("input_tokens")
        out_toks = metadata.get("output_tokens")
        cost = metadata.get("usd_cost")
        provider_response = metadata.get("provider_response") or {}
        usage = provider_response.get("usage") or {}
        if in_toks is None and out_toks is None and usage:
            in_toks = usage.get("input_tokens", 0) or 0
            out_toks = usage.get("output_tokens", 0) or 0
            if cost is None and provider_response.get("provider") and provider_response.get("model"):
                cost = self.cost_model_call(provider_response["provider"], provider_response["model"], in_toks, out_toks)
        return in_toks or 0, out_toks or 0, cost or 0.0

    def get_usage_stats(self, user_id: Optional[str] = None) -> Dict[str, Any]:
        messages = self.get_messages(user_id)
        models = {}
        tools  = {}

        for msg in messages:
            mtype = msg["type"]
            src   = msg["source"]
            content = msg["message"]
            metadata = self._extract_metadata_from_blocks(content)
            in_toks, out_toks, cost = self._usage_from_metadata(metadata)

            if mtype == "agent":
                key = msg.get("model") or "unknown"
                m = models.setdefault(key, {"input_tokens": 0, "output_tokens": 0, "usd_cost": 0.0})
                m["input_tokens"]  += in_toks
                m["output_tokens"] += out_toks
                m["usd_cost"]      += cost

            elif mtype == "tool":
                t = tools.setdefault(src, {"calls": 0, "usd_cost": 0.0})
                t["calls"]     += 1
                t["usd_cost"]  += cost

        models_overall = {"input_tokens": 0, "output_tokens": 0, "usd_cost": 0.0}
        for v in models.values():
            models_overall["input_tokens"]  += v["input_tokens"]
            models_overall["output_tokens"] += v["output_tokens"]
            models_overall["usd_cost"]      += v["usd_cost"]

        tools_overall = {"calls": 0, "usd_cost": 0.0}
        for v in tools.values():
            tools_overall["calls"]    += v["calls"]
            tools_overall["usd_cost"] += v["usd_cost"]

        grand_total = models_overall["usd_cost"] + tools_overall["usd_cost"]

        models["overall"] = models_overall
        tools["overall"] = tools_overall

        return {
            "models": models,
            "tools":  tools,
            "overall": {"usd_cost": grand_total}
        }

    def _build_agent_prompt(self,
        general_desc: str,
        name: str,
        specific_desc: str, 
        required_outputs: dict
    ) -> str:

        prompt = f"System general description: {general_desc.strip()}\n"
    
        lines = []
        lines.append(f"You are {name}, an agent who is part of this system.")
        lines.append(f"Your task has been defined as follows:{specific_desc.strip()}\n")
        lines.append("You must always and only answer in JSON format.")
        lines.append("Below is the JSON structure you must produce:")
        lines.append("")
        lines.append("{")
    
        for field_name, info in required_outputs.items():
            if isinstance(info, dict):
                field_type = info.get("type", "string")
                field_desc = info.get("description", str(info))
                line = f'  "{field_name}" ({field_type}): "{field_desc}",'
            else:
                field_desc = info
                line = f'  "{field_name}": "{field_desc}",'
            lines.append(line)
    
        if len(lines) > 3:
            last_line = lines[-1]
            if last_line.endswith(","):
                lines[-1] = last_line[:-1]
    
        lines.append("}")
    
        prompt += "\n".join(lines)

        prompt += (
            "In this system, messages are exchanged between different components (users, agents, tools, etc.).\n"
            "To help you understand the origin of each message, they include a 'source', which indicates the originator of the message (e.g., 'user', 'my_agent', 'my_tool').\n"
            "When you receive a message, remember that the 'source' tells you who sent it.\n"
            "You do not need to include the 'source' in your output, since they will be added by the system. Focus solely on producing the JSON structure with the required fields defined above.\n"
            "You never need to include things like '```json' or anything else. Just the bare object: {'required_output_name': 'required_output_value', ...}, with one field per required output, is enough for the system to parse it correctly. If you do something differently, the system will fail.\n"
        )

        return prompt
    
    def create_agent(
        self,
        name: Optional[str] = None,
        system: str = "You are a helpful assistant",
        required_outputs: Optional[Union[Dict[str, Any], str]] = None,
        models: List[Dict[str, str]] = None,
        default_output: Optional[Dict[str, Any]] = None,
        positive_filter: Optional[List[str]] = None,
        negative_filter: Optional[List[str]] = None,
        model_params: Optional[Dict[str, Any]] = None,
        include_timestamp: Optional[bool] = None,
        description: str = None,
        timeout: Optional[int] = None,
        max_context_messages: Optional[int] = None
    ):
        if name is None:
            name = self._generate_agent_name()
    
        if name in self.agents:
            raise ValueError(f"[Manager] Agent '{name}' already exists.")

        inherited_settings = {
            setting for setting, value in (
                ("models", models), ("timeout", timeout), ("include_timestamp", include_timestamp),
                ("max_context_messages", max_context_messages),
            )
            if value is None
        }

        if models is None:
            models = copy.deepcopy(self.default_models)
        else:
            models = copy.deepcopy(models)
        self._register_model_infos(models)
    
        if required_outputs is None:
            required_outputs = {"response": "Text to send to user."}
        if isinstance(required_outputs, str):
            required_outputs = {"response": required_outputs}
        else:
            required_outputs = copy.deepcopy(required_outputs)

        final_default_output = (
            copy.deepcopy(default_output)
            if default_output is not None
            else {"response": "No valid response."}
        )
    
        final_prompt = self._build_agent_prompt(
            self.general_system_description,
            name,
            system,
            required_outputs
        )

        final_timeout = timeout if timeout is not None else self.timeout
    
        agent = Agent(
            name=name,
            system_prompt=final_prompt,
            system_prompt_original=system,
            required_outputs=required_outputs,
            models=models,
            default_output=final_default_output,
            positive_filter=positive_filter,
            negative_filter=negative_filter,
            general_system_description=self.general_system_description,
            model_params=model_params,
            include_timestamp=include_timestamp if include_timestamp is not None else self.include_timestamp,
            description=description,
            timeout=final_timeout,
            max_context_messages=self._validate_max_context_messages(
                max_context_messages if max_context_messages is not None else getattr(self, "max_context_messages", None)
            ),
        )

        agent.manager = self
        agent._inherited_settings = inherited_settings
        self.agents[name] = agent
        self._component_order.append(name)

        return name

    def _generate_numbered_name(self, prefix: str, existing_names) -> str:
        numbers = []
        for name in existing_names:
            if not isinstance(name, str) or not name.startswith(prefix):
                continue
            suffix = name[len(prefix):]
            if suffix.isdigit():
                numbers.append(int(suffix))

        next_number = max(numbers, default=0) + 1
        candidate = f"{prefix}{next_number}"
        existing = set(existing_names)
        while candidate in existing:
            next_number += 1
            candidate = f"{prefix}{next_number}"
        return candidate

    def _generate_agent_name(self) -> str:
        return self._generate_numbered_name("agent-", self.agents.keys())

    def create_tool(
        self,
        name: str,
        inputs: Dict[str, str],
        outputs: Dict[str, str],
        function: Callable,
        default_output: Optional[Dict[str, Any]] = None,
        description: str = None
    ):
        if name in self.tools:
            raise ValueError(f"[Manager] Tool '{name}' already exists.")
        t = Tool(name, inputs, outputs, function, default_output, description)
        t.manager = self
        self.tools[name] = t
        self._component_order.append(name)

        return name

    def create_process(self, name: str, function: Callable, description: str = None):
        if name in self.processes:
            raise ValueError(f"[Manager] Process '{name}' already exists.")
        p = Process(name, function, description)
        p.manager = self
        self.processes[name] = p
        self._component_order.append(name)
        return name

    def create_automation(
        self,
        name: Optional[str] = None,
        sequence: List[Union[str, dict]] = None,
        description: str = None,
        parallel: bool = True
    ):
        if name is None:
            name = self._generate_automation_name()

        if name in self.automations:
            raise ValueError(f"Automation '{name}' already exists.")

        automation = Automation(
            name=name,
            sequence=sequence,
            description=description,
            parallel=parallel,
        )
        automation.manager = self
        self.automations[name] = automation
        self._component_order.append(name)

        return name

    def _generate_automation_name(self) -> str:
        return self._generate_numbered_name("automation-", self.automations.keys())
    
    def link_tool_to_agent_as_output(self, tool_name: str, agent_name: str):
        if tool_name not in self.tools:
            raise ValueError(f"Tool '{tool_name}' not found.")
        if agent_name not in self.agents:
            raise ValueError(f"Agent '{agent_name}' not found.")
        tool = self.tools[tool_name]
        agent = self.agents[agent_name]

        if len(agent.required_outputs) == 1 and "response" in agent.required_outputs:
            del agent.required_outputs["response"]

        changed = False
        for inp_name, inp_desc in tool.inputs.items():
            if inp_name not in agent.required_outputs:
                agent.required_outputs[inp_name] = inp_desc
                changed = True

        if changed:
            new_prompt = self._build_agent_prompt(
                self.general_system_description,
                agent_name,
                agent.system_prompt_original,
                agent.required_outputs
            )
            agent.system_prompt = new_prompt

    def link_tool_to_agent_as_input(self, tool_name: str, agent_name: str):
        if tool_name not in self.tools:
            raise ValueError(f"Tool '{tool_name}' not found.")
        if agent_name not in self.agents:
            raise ValueError(f"Agent '{agent_name}' not found.")
        tool = self.tools[tool_name]
        agent = self.agents[agent_name]

        if agent.negative_filter and f"{tool_name}" in agent.negative_filter:
            agent.negative_filter.remove(f"{tool_name}")

        if agent.positive_filter is not None and f"{tool_name}" not in agent.positive_filter:
            agent.positive_filter.append(f"{tool_name}")

        extra = "\n\nPay attention to the following tool output:\n"
        for out_name, out_desc in tool.outputs.items():
            extra += f"'{out_name}': {out_desc}\n"
        agent.system_prompt += extra

    def link(self, name1: str, name2: str):
        is_tool_1 = name1 in self.tools
        is_tool_2 = name2 in self.tools
        is_agent_1 = name1 in self.agents
        is_agent_2 = name2 in self.agents

        if is_tool_1 and is_agent_2:
            self.link_tool_to_agent_as_input(name1, name2)
        elif is_agent_1 and is_tool_2:
            self.link_tool_to_agent_as_output(name2, name1)
        else:
            raise ValueError(
                f"Invalid linkage: Ensure one of the components is a tool and the other is an agent.\n"
                f"Tools: {list(self.tools.keys())}, Agents: {list(self.agents.keys())}"
            )

    def _get_component(self, name: str) -> Optional[Component]:
        if name in self.agents:
            return self.agents[name]
        if name in self.tools:
            return self.tools[name]
        if name in self.processes:
            return self.processes[name]
        if name in self.automations:
            return self.automations[name]
        return None


    def _run_internal(
            self,
            component_name: Optional[str],
            input: Optional[Any],
            user_id: Optional[str],
            role: Optional[str],
            verbose: bool,
            target_input: Optional[str],
            target_index: Optional[int],
            target_custom: Optional[list],
            on_update: Optional[Callable],
            on_update_params: Optional[Dict] = None,
            return_token_count = False
        ) -> Dict:

        if user_id:
            self.set_current_user(user_id)
        elif not self._uid():
            new_user = str(uuid.uuid4())
            self.set_current_user(new_user)

        db_conn = self._get_user_db()

        if input is not None:
            store_role = role or "user"

            if store_role == "user":
                processed_input = input
                if isinstance(input, str):
                    processed_input = {"response": input}
                self.add_blocks(processed_input, role="user", msg_type="user")
                if verbose:
                    logger.debug("[Manager] Saved user input")
            else:
                self._save_message(db_conn, store_role, input, store_role)
                logger.debug("[Manager] Saved developer input")

        if component_name is None:
            imported = getattr(self, "_imported_component_names", set())
            if not self.automations or len(self.automations) < 1:
                if verbose:
                    logger.info("[Manager] Using default automation.")
                default_automation_name = "default_automation"
                # Imported library components only run when a sequence names them.
                default_automation_sequence = [name for name in self._component_order if name not in imported]
                if default_automation_name not in self.automations:
                    self.create_automation(name=default_automation_name, sequence=default_automation_sequence)
                comp = self._get_component(default_automation_name)
            else:
                # Prefer the latest automation defined by this system over imported ones.
                own_automations = [name for name in self.automations if name not in imported]
                automation_name = (own_automations or list(self.automations))[-1]
                if verbose:
                    logger.info(f"[Manager] Using automation: {automation_name}")
                comp = self._get_component(automation_name)
        else:
            comp = self._get_component(component_name)
            if not comp:
                raise ValueError(f"[Manager] Component '{component_name}' not found.")

        if isinstance(comp, Automation):
            if verbose:
                logger.debug(f"[Manager] Running Automation: {component_name or comp.name}")
            
            if on_update_params:
                output_dict = comp.run(
                    verbose=verbose,
                    on_update_params = on_update_params,
                    on_update=lambda messages, manager, on_update_params: self._invoke_callback(on_update, messages, manager, on_update_params),
                    return_token_count=return_token_count
                )
            else:
                output_dict = comp.run(
                    verbose=verbose,
                    on_update=lambda messages, manager: self._invoke_callback(on_update, messages, manager),
                    return_token_count=return_token_count
                )
        else:
            if verbose:
                logger.debug(f"[Manager] Running {component_name or comp.name} with target_input={target_input}, "
                    f"target_index={target_index}, target_custom={target_custom}")
                
            if isinstance(comp, Agent):
                output_dict = comp.run(
                    verbose=verbose,
                    target_input=target_input,
                    target_index=target_index,
                    target_custom=target_custom,
                    return_token_count=return_token_count
                )
            else:
                output_dict = comp.run(
                    verbose=verbose,
                    target_input=target_input,
                    target_index=target_index,
                    target_custom=target_custom
                )

        self._save_component_output(db_conn, comp, output_dict, verbose=verbose)

        # Automations call on_update after each step; a single component calls it once its own
        # output is in the history, so the callback sees what the component produced.
        if on_update and not isinstance(comp, Automation):
            self._invoke_callback(on_update, self.get_messages(user_id), self, on_update_params)

        return output_dict


    @_scoped_to_user_id
    def run(
        self,
        input: Optional[Any] = None,
        component_name: Optional[str] = None,
        user_id: Optional[str] = None,
        role: Optional[str] = None,
        verbose: bool = False,
        target_input: Optional[str] = None,
        target_index: Optional[int] = None,
        target_custom: Optional[list] = None,
        blocking: bool = True,
        on_update: Optional[Callable] = None,
        on_complete: Optional[Callable] = None,
        on_update_params: Optional[Dict] = None,
        on_complete_params: Optional[Dict] = None,
        return_token_count = False
    ) -> Dict:
        on_update = on_update or self.on_update
        on_complete = on_complete or self.on_complete

        run_user_id = user_id or self._uid()
        if not run_user_id:
            run_user_id = str(uuid.uuid4())
            self.set_current_user(run_user_id)

        if return_token_count and blocking:
            _uid = user_id or self._uid()
            prev_usage = self.get_usage_stats(_uid)
        else:
            prev_usage = None

        def task():
            self._run_internal(
                component_name, input, run_user_id, role, verbose, target_input, target_index, target_custom, on_update, on_update_params, return_token_count
            )
            if on_complete:
                self._invoke_callback(on_complete, self.get_messages(run_user_id), self, on_complete_params)

        if blocking:
            self._run_internal(
                component_name, input, run_user_id, role, verbose, target_input, target_index, target_custom, on_update, on_update_params, return_token_count
            )

            last_content_str = self._get_last_message_content(run_user_id)
            final_blocks = json.loads(last_content_str)

            if return_token_count and prev_usage is not None:
                _uid = user_id or self._uid()
                post_usage = self.get_usage_stats(_uid)

                delta_in   = post_usage["models"]["overall"]["input_tokens"]   - prev_usage["models"]["overall"]["input_tokens"]
                delta_out  = post_usage["models"]["overall"]["output_tokens"]  - prev_usage["models"]["overall"]["output_tokens"]
                delta_mcost = post_usage["models"]["overall"]["usd_cost"]      - prev_usage["models"]["overall"]["usd_cost"]
                delta_tcost = post_usage["tools"]["overall"]["usd_cost"]       - prev_usage["tools"]["overall"]["usd_cost"]
                delta_total = post_usage["overall"]["usd_cost"]                - prev_usage["overall"]["usd_cost"]

                usage_summary = {
                    "input_tokens":  delta_in,
                    "output_tokens": delta_out,
                    "models_cost":   round(delta_mcost, 6),
                    "tools_cost":    round(delta_tcost, 6),
                    "total_cost":    round(delta_total, 6)
                }

                if verbose:
                    logger.info(
                        f"[Usage] +{delta_in} in / +{delta_out} out tokens -> "
                        f"${usage_summary['total_cost']:.6f} "
                        f"(models: ${usage_summary['models_cost']:.6f}, "
                        f"tools: ${usage_summary['tools_cost']:.6f})"
                    )

                if final_blocks and isinstance(final_blocks, list):
                    final_blocks[0].setdefault("metadata", {})
                    final_blocks[0]["metadata"]["usage_summary"] = usage_summary

            if on_complete:
                self._invoke_callback(on_complete, self.get_messages(run_user_id), self, on_complete_params)
            return final_blocks
        else:
            thread = threading.Thread(target=task)
            thread.daemon = True
            thread.start()
            return None

    def save_file(self, obj: Any, user_id = None) -> str:
        uid = str(user_id) if user_id is not None else str(self._active_user_id() or "unknown")
        return self._store_file(obj, uid)


    def build_from_json(self, json_path: str):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                system_definition = json.load(f)
        except OSError as e:
            logger.error(f"Error opening JSON file at {json_path}: {e}")
            raise FileNotFoundError(f"Cannot open MAS config JSON at {json_path}") from e
        except json.JSONDecodeError as e:
            logger.error(f"Error decoding JSON from file at {json_path}: {e}")
            raise

        if not isinstance(system_definition, dict):
            raise ValueError(f"MAS config JSON at {json_path} must contain an object.")
        if not system_definition:
            raise ValueError(f"MAS config JSON at {json_path} is empty.")

        general_params = system_definition.get("general_parameters", {})

        self._json_general_parameters = set(general_params)
        explicit = getattr(self, "_explicit_args", {})

        def setting(key, default, json_key=None):
            # Explicit constructor argument > general_parameters > library default.
            if key in explicit:
                return explicit[key]
            return general_params.get(json_key or key, default)

        self.base_directory = os.path.abspath(setting("base_directory", self.base_directory))
        self.general_system_description = setting("general_system_description", "This is a multi-agent system.")
        self.functions = setting("functions", "fns.py")
        self._configure_variables(general_params.get("variables", []))

        if isinstance(self.functions, str):
            self.functions = [self.functions]
        elif isinstance(self.functions, list):
            self.functions = self.functions
        else:
            self.functions = []

        self.default_models = copy.deepcopy(setting("default_models", self.default_models))
        if "model_failure_policy" not in explicit and "model_failure_policy" in general_params:
            self._configure_model_failure_policy(general_params.get("model_failure_policy"))
        self._register_model_infos(self.default_models)
        self.on_update = self._resolve_callable(setting("on_update", None))
        self.on_complete = self._resolve_callable(setting("on_complete", None))
        self.include_timestamp = bool(setting("include_timestamp", False))
        self.max_context_messages = self._validate_max_context_messages(setting("max_context_messages", None))
        self._usage_logging_enabled = bool(setting("usage_logging", self._usage_logging_enabled))
        self.timezone = setting("timezone", "UTC")

        history_storage = general_params.get("history_storage", {})
        if history_storage is None:
            history_storage = {}
        if not isinstance(history_storage, dict):
            raise ValueError("general_parameters.history_storage must be a JSON object.")

        def history_setting(key, nested_keys, flat_keys, default):
            if key in explicit:
                return explicit[key]
            for nested in nested_keys:
                if nested in history_storage:
                    return history_storage[nested]
            for flat in flat_keys:
                if flat in general_params:
                    return general_params[flat]
            return default

        self._configure_history_storage(
            mode=history_setting("history_mode", ["mode"], ["history_mode"], self.history_mode),
            rotation=history_setting("history_rotation", ["rotation"], ["history_rotation"], self.history_rotation),
            max_messages=history_setting(
                "history_max_messages", ["max_messages"], ["history_max_messages"], self.history_max_messages
            ),
            period=history_setting(
                "history_period",
                ["period", "period_seconds"],
                ["history_period", "history_period_seconds"],
                self.history_period,
            ),
            compression=history_setting(
                "history_compression", ["compression"], ["history_compression"], self.history_compression
            ),
            provider_metadata=history_setting(
                "history_provider_metadata",
                ["provider_metadata"],
                ["history_provider_metadata"],
                self.history_provider_metadata,
            ),
        )

        admin_user_id = setting("admin_user_id", getattr(self, "admin_user_id", None))
        self.admin_user_id = str(admin_user_id) if admin_user_id is not None else None

        history_folder = general_params.get("history_folder")
        if history_folder:
            if os.path.isabs(history_folder):
                self.history_folder = history_folder
            else:
                self.history_folder = os.path.join(self.base_directory, history_folder)
        else:
            self.history_folder = os.path.join(self.base_directory, "history")

        files_folder = general_params.get("files_folder")
        if files_folder:
            if os.path.isabs(files_folder):
                self.files_folder = files_folder
            else:
                self.files_folder = os.path.join(self.base_directory, files_folder)
        else:
            self.files_folder = os.path.join(self.base_directory, "files")

        # Imports from the config and from the constructor are combined.
        json_imports = self._normalize_imports(general_params.get("imports"))
        ctor_imports = self._normalize_imports(explicit.get("imports"))
        self.imports = json_imports + [item for item in ctor_imports if item not in json_imports]

        self._resolve_api_keys_path(setting("api_keys_path", None))

        self.costs_path = setting("costs_path", None)
        self._load_costs()

        if self.timeout is None:
            self.timeout = general_params.get("timeout", 120)

        components = system_definition.get("components", [])
        for component in components:
            self._create_component_from_json(component)

        links = system_definition.get("links", {})
        for input_component, output_component in links.items():
            try:
                self.link(input_component, output_component)
            except ValueError as e:
                logger.error(f"Warning: Could not create link from '{input_component}' to '{output_component}'. Error: {e}")

    @staticmethod
    def _validate_max_context_messages(value) -> Optional[int]:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError("max_context_messages must be a positive integer or None (no limit).")
        return value

    @staticmethod
    def _normalize_imports(imports) -> List[str]:
        if not imports:
            return []
        if isinstance(imports, str):
            return [imports]
        if isinstance(imports, list):
            return list(imports)
        raise ValueError("Imports must be list or string")

    def _configure_variables(self, variables: Any) -> None:
        if variables in (None, ""):
            variables = []
        if isinstance(variables, dict):
            variables = [
                {"key": key, **(spec if isinstance(spec, dict) else {"default": spec})}
                for key, spec in variables.items()
            ]
        if not isinstance(variables, list):
            raise ValueError("general_parameters.variables must be a list of objects.")

        definitions: Dict[str, Dict[str, Any]] = {}
        for item in variables:
            if not isinstance(item, dict):
                raise ValueError("Each variable definition must be an object.")
            key = item.get("key")
            if not isinstance(key, str) or not key.strip():
                raise ValueError("Each variable definition must include a non-empty string 'key'.")
            if "default" not in item:
                raise ValueError(f"Variable definition for '{key}' must include a 'default'.")
            key = key.strip()
            if key in definitions:
                raise ValueError(f"Duplicate variable definition for '{key}'.")

            definition = {
                "key": key,
                "type": copy.deepcopy(item.get("type")),
                "default": copy.deepcopy(item.get("default")),
                "has_default": True,
            }
            self._validate_variable_value(key, definition["default"], definition=definition)
            definitions[key] = definition

        with self._variable_lock:
            self.variable_definitions = definitions

    def define_variable(self, key: str, type: Any = None, default: Any = None) -> None:
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Variable key must be a non-empty string.")
        key = key.strip()
        definition = {"key": key, "type": copy.deepcopy(type), "default": copy.deepcopy(default), "has_default": True}
        self._validate_variable_value(key, definition["default"], definition=definition)
        with self._variable_lock:
            self.variable_definitions[key] = definition

    def _is_component_parameter_key(self, key: str) -> bool:
        if not isinstance(key, str) or ":" not in key:
            return False
        component_name, parameter_name = key.split(":", 1)
        return bool(component_name.strip() and parameter_name.strip())

    def _is_known_variable_key(self, key: str) -> bool:
        return key in self.variable_definitions or self._is_component_parameter_key(key)

    def _validate_variable_key(self, key: Any) -> str:
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Variable block key must be a non-empty string.")
        key = key.strip()
        if not self._is_known_variable_key(key):
            raise ValueError(
                f"Unknown variable '{key}'. Define it in general_parameters.variables "
                "or use a component parameter key like 'component:param'."
            )
        return key

    def _validate_variable_value(
        self,
        key: str,
        value: Any,
        *,
        definition: Optional[Dict[str, Any]] = None
    ) -> Any:
        definition = definition if definition is not None else self.variable_definitions.get(key)
        if not definition:
            return value

        expected = definition.get("type")
        if expected is None:
            return value

        if isinstance(expected, list):
            if value not in expected:
                raise ValueError(
                    f"Variable '{key}' must be one of {expected!r}; got {value!r}."
                )
            return value

        if isinstance(expected, str):
            type_name = expected.strip().lower()
            if type_name in ("any", "*"):
                return value
            checks = {
                "str": lambda v: isinstance(v, str),
                "string": lambda v: isinstance(v, str),
                "int": lambda v: isinstance(v, int) and not isinstance(v, bool),
                "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
                "float": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
                "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
                "bool": lambda v: isinstance(v, bool),
                "boolean": lambda v: isinstance(v, bool),
                "dict": lambda v: isinstance(v, dict),
                "object": lambda v: isinstance(v, dict),
                "list": lambda v: isinstance(v, list),
                "array": lambda v: isinstance(v, list),
                "none": lambda v: v is None,
                "null": lambda v: v is None,
            }
            checker = checks.get(type_name)
            if checker is None:
                raise ValueError(f"Unsupported type for variable '{key}': {expected!r}.")
            if not checker(value):
                raise ValueError(
                    f"Variable '{key}' must be of type '{expected}'; got {type(value).__name__}."
                )
            return value

        raise ValueError(f"Unsupported type declaration for variable '{key}': {expected!r}.")

    def _normalize_variable_block(self, block: Dict[str, Any], user_id: Optional[str] = None) -> Dict[str, Any]:
        normalized = copy.deepcopy(block)
        key = self._validate_variable_key(normalized.get("key"))
        value = normalized.get("value")
        value = self._persist_non_json_values(value, user_id)
        normalized["key"] = key
        normalized["value"] = self._validate_variable_value(key, value)
        return normalized

    def _iter_variable_blocks_from_rows(self, rows: List[tuple]):
        for row in rows:
            content = row[1]
            try:
                blocks = json.loads(content) if isinstance(content, str) else content
            except (json.JSONDecodeError, TypeError):
                continue

            if isinstance(blocks, dict):
                blocks = [blocks]
            if not isinstance(blocks, list):
                continue

            for block in blocks:
                if isinstance(block, dict) and block.get("type") == "variable":
                    yield block

    def get_variables(self, user_id: Optional[str] = None) -> Dict[str, Any]:
        with self._variable_lock:
            values = {
                key: copy.deepcopy(definition.get("default"))
                for key, definition in self.variable_definitions.items()
            }

        uid = str(user_id) if user_id is not None else self._active_user_id()
        if not uid:
            return values

        conn = self._ensure_user_db(uid)
        rows = self._get_all_messages(conn, user_id=uid)
        for block in self._iter_variable_blocks_from_rows(rows):
            key = self._validate_variable_key(block.get("key"))
            values[key] = self._validate_variable_value(key, block.get("value"))

        return values

    def get_variable(self, key: str, user_id: Optional[str] = None) -> Any:
        key = self._validate_variable_key(key)
        return copy.deepcopy(self.get_variables(user_id).get(key))

    def get_component_parameter_overrides(
        self,
        component_name: str,
        user_id: Optional[str] = None
    ) -> Dict[str, Any]:
        prefix = f"{component_name}:"
        return {
            key[len(prefix):]: value
            for key, value in self.get_variables(user_id).items()
            if isinstance(key, str) and key.startswith(prefix)
        }

    @_scoped_to_user_id
    def set_variable(self, key: str, value: Any, user_id: Optional[str] = None) -> int:
        key = self._validate_variable_key(key)
        value = self._validate_variable_value(key, value)
        self.ensure_user()
        conn = self._get_user_db()
        return self._save_message(
            conn,
            "variable",
            {"type": "variable", "key": key, "value": value},
            "variable"
        )

    def _lookup_variable_for_template(self, key: str, user_id: Optional[str] = None) -> Any:
        if not self._is_known_variable_key(key):
            raise ValueError(f"Unknown variable placeholder '${key}$'.")
        return self.get_variables(user_id).get(key)

    def resolve_runtime_value(
        self,
        value: Any,
        user_id: Optional[str] = None,
        component_name: Optional[str] = None
    ) -> Any:
        placeholder_re = re.compile(r"\$([A-Za-z0-9_.:-]+)\$")
        uid = str(user_id) if user_id is not None else self._active_user_id()

        def resolve_string(text: str) -> Any:
            full = re.fullmatch(r"\$([A-Za-z0-9_.:-]+)\$", text.strip())
            if full:
                return copy.deepcopy(self._lookup_variable_for_template(full.group(1), uid))

            def replace(match):
                raw = self._lookup_variable_for_template(match.group(1), uid)
                if raw is None:
                    return ""
                if isinstance(raw, (dict, list)):
                    return json.dumps(raw, ensure_ascii=False)
                return str(raw)

            return placeholder_re.sub(replace, text)

        if isinstance(value, str):
            return resolve_string(value)
        if isinstance(value, list):
            return [self.resolve_runtime_value(item, uid, component_name) for item in value]
        if isinstance(value, dict):
            return {
                key: self.resolve_runtime_value(item, uid, component_name)
                for key, item in value.items()
            }
        return copy.deepcopy(value)

    def _agent_prompt_suffix(self, agent: Agent) -> str:
        try:
            base_prompt = self._build_agent_prompt(
                agent.general_system_description,
                agent.name,
                agent.system_prompt_original,
                agent.required_outputs
            )
            if isinstance(agent.system_prompt, str) and agent.system_prompt.startswith(base_prompt):
                return agent.system_prompt[len(base_prompt):]
        except Exception:
            pass
        return ""

    def resolve_component_runtime_config(
        self,
        component: Component,
        user_id: Optional[str] = None
    ) -> Dict[str, Any]:
        uid = str(user_id) if user_id is not None else self._active_user_id()
        name = component.name
        overrides = self.get_component_parameter_overrides(name, uid)
        config: Dict[str, Any] = {}

        if isinstance(component, Agent):
            required_outputs = self.resolve_runtime_value(component.required_outputs, uid, name)
            specific_system = self.resolve_runtime_value(component.system_prompt_original, uid, name)
            general_desc = self.resolve_runtime_value(component.general_system_description, uid, name)

            if "required_outputs" in overrides:
                required_outputs = copy.deepcopy(overrides["required_outputs"])
            if "system" in overrides:
                specific_system = str(overrides["system"])

            if self._agent_prompt_suffix(component):
                prompt = self._build_agent_prompt(general_desc, name, specific_system, required_outputs)
                prompt += self.resolve_runtime_value(self._agent_prompt_suffix(component), uid, name)
            else:
                prompt = self.resolve_runtime_value(component.system_prompt, uid, name)
            if "system_prompt" in overrides:
                prompt = str(overrides["system_prompt"])

            models = self.resolve_runtime_value(component.models, uid, name)
            if "models" in overrides:
                models = copy.deepcopy(overrides["models"])
            if isinstance(models, dict):
                models = [models]
            if models is None:
                models = []
            models = copy.deepcopy(models)
            if ("provider" in overrides or "model" in overrides or "base_url" in overrides) and not models:
                models = [{}]
            if models:
                if "provider" in overrides:
                    models[0]["provider"] = overrides["provider"]
                if "model" in overrides:
                    models[0]["model"] = overrides["model"]
                if "base_url" in overrides:
                    models[0]["base_url"] = overrides["base_url"]

            model_params = self.resolve_runtime_value(component.model_params or {}, uid, name)
            if not isinstance(model_params, dict):
                model_params = {}
            if "model_params" in overrides and isinstance(overrides["model_params"], dict):
                model_params.update(copy.deepcopy(overrides["model_params"]))
            reserved = {
                "system", "system_prompt", "required_outputs", "models",
                "provider", "model", "default_output", "timeout",
                "positive_filter", "negative_filter", "include_timestamp", "max_context_messages"
            }
            for param_name, param_value in overrides.items():
                if param_name in reserved:
                    continue
                model_params[param_name] = copy.deepcopy(param_value)

            config.update({
                "system_prompt": prompt,
                "required_outputs": required_outputs,
                "models": models,
                "model_params": model_params,
                "default_output": copy.deepcopy(overrides.get(
                    "default_output",
                    self.resolve_runtime_value(component.default_output, uid, name)
                )),
                "timeout": copy.deepcopy(overrides.get(
                    "timeout",
                    self.resolve_runtime_value(component.timeout, uid, name)
                )),
                "positive_filter": copy.deepcopy(overrides.get(
                    "positive_filter",
                    self.resolve_runtime_value(component.positive_filter, uid, name)
                )),
                "negative_filter": copy.deepcopy(overrides.get(
                    "negative_filter",
                    self.resolve_runtime_value(component.negative_filter, uid, name)
                )),
                "include_timestamp": copy.deepcopy(overrides.get(
                    "include_timestamp",
                    self.resolve_runtime_value(component.include_timestamp, uid, name)
                )),
                "max_context_messages": copy.deepcopy(overrides.get(
                    "max_context_messages",
                    self.resolve_runtime_value(getattr(component, "max_context_messages", None), uid, name)
                )),
            })
        else:
            for attr in ("default_output", "inputs", "outputs", "sequence", "parallel", "description"):
                if hasattr(component, attr):
                    config[attr] = self.resolve_runtime_value(getattr(component, attr), uid, name)
            for param_name, param_value in overrides.items():
                config[param_name] = copy.deepcopy(param_value)

        return config

    def _push_runtime_component_config(self, component_name: str, config: Dict[str, Any]) -> None:
        if not hasattr(self, "_tls"):
            self._tls = threading.local()
        stack = getattr(self._tls, "runtime_component_configs", None)
        if stack is None:
            stack = {}
            self._tls.runtime_component_configs = stack
        stack.setdefault(component_name, []).append(config)

    def _pop_runtime_component_config(self, component_name: str) -> None:
        stack = getattr(self._tls, "runtime_component_configs", None)
        if not stack or component_name not in stack:
            return
        stack[component_name].pop()
        if not stack[component_name]:
            del stack[component_name]

    def _get_runtime_component_config(self, component_name: str) -> Optional[Dict[str, Any]]:
        stack = getattr(self._tls, "runtime_component_configs", None)
        if not stack:
            return None
        component_stack = stack.get(component_name)
        if not component_stack:
            return None
        return component_stack[-1]

    def _create_component_from_json(self, component: dict):
        component_type = component.get("type")
        name = component.get("name")
        description = component.get("description")

        if not component_type:
            raise ValueError("Component must have a 'type'.")
        
        if not name:
            if component_type == "agent":
                name = self._generate_agent_name()
            elif component_type == "automation":
                name = self._generate_automation_name()
            else:
                raise ValueError(
                    f"Component type '{component_type}' must have a 'name'."
                )

        if component_type == "agent":
            agent_name = self.create_agent(
                name=name,
                system=component.get("system", "You are a helpful assistant."),
                required_outputs=component.get("required_outputs", {"response": "Text to send to user."}),
                models=component.get("models"),
                default_output=component.get("default_output", {"response": "No valid response."}),
                positive_filter=component.get("positive_filter"),
                negative_filter=component.get("negative_filter"),
                include_timestamp=component.get("include_timestamp"),
                max_context_messages=component.get("max_context_messages"),
                model_params=component.get("model_params"),
                description=description,
                timeout=component.get("timeout")
            )

            uses_tool = component.get("uses_tool")
            if uses_tool:
                if not hasattr(self, 'pending_links'):
                    self.pending_links = []
                self.pending_links.append((agent_name, uses_tool))

        elif component_type == "tool":
            fn = component.get("function")
            if not fn:
                raise ValueError("Tool must have a 'function'.")
          
            self.create_tool(
                name=name,
                inputs=component.get("inputs", {}),
                outputs=component.get("outputs", {}),
                function=self._get_function_from_string(fn),
                default_output=component.get("default_output", None),
                description=description
            )

        elif component_type == "process":
            fn = component.get("function")
            if not fn:
                raise ValueError("Process must have a 'function'.")
            self.create_process(
                name=name,
                function=self._get_function_from_string(fn),
                description=description
            )

        elif component_type == "automation":
            self.create_automation(
                name=name,
                sequence=self._resolve_automation_sequence(component.get("sequence", [])),
                description=description,
                parallel=component.get("parallel", True)
            )

        else:
            raise ValueError(f"Unsupported component type: {component_type}")

    def _get_function_from_string(self, ref: str) -> Callable:
        ref = ref.strip()
        if not ref:
            raise ValueError(f"Empty function reference.")

        if ":" in ref and not ref.startswith("fn:"):
            file_part, func_name = ref.rsplit(":", 1)
            file_path = file_part.strip()
            func_name = func_name.strip()
            return self._load_function_from_file(file_path, func_name)

        if ref.startswith("fn:"):
            func_name = ref[3:].strip()
            for candidate_path in self.functions:
                try:
                    return self._load_function_from_file(candidate_path, func_name)
                except AttributeError:
                    pass

            raise ValueError(f"Function '{func_name}' not found in any file specified by 'self.functions'.")

        raise ValueError(f"Invalid function reference '{ref}'. Must be 'file.py:func' or 'fn:func'.")

    def _load_function_from_file(self, file_path: str, function_name: str) -> Callable:
        if file_path == "":
            raise FileNotFoundError(f"Empty file path found when trying to search for function: {function_name}")

        base_name, ext = os.path.splitext(file_path)
        if not ext:
            ext = ".py"
            file_path = base_name + ext

        resolved_path = None
        if not os.path.isabs(file_path):
            candidate_local = os.path.join(self.base_directory, file_path)
            candidate_local = os.path.normpath(candidate_local)
            if os.path.exists(candidate_local):
                resolved_path = candidate_local
            else:
                short_name = os.path.splitext(os.path.basename(file_path))[0]
                fetched = self._load_local_py_if_exists(short_name)
                if fetched:
                    resolved_path = fetched
        else:
            if os.path.exists(file_path):
                resolved_path = file_path

        if not resolved_path:
            raise FileNotFoundError(f"Cannot find Python file for '{file_path}' locally or on GitHub.")


        if resolved_path not in self._function_cache:
            if not os.path.exists(resolved_path):
                raise FileNotFoundError(f"Cannot find function file: {resolved_path}")
            spec = importlib.util.spec_from_file_location(f"dynamic_{id(self)}", resolved_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self._function_cache[resolved_path] = mod

        module = self._function_cache[resolved_path]
        if not hasattr(module, function_name):
            raise AttributeError(f"Function '{function_name}' not found in '{resolved_path}'.")
        return getattr(module, function_name)
    
    def _load_local_py_if_exists(self, filename_no_ext: str) -> str:
        return _packaged_lib_file(f"{filename_no_ext}.py")
        
    def _resolve_automation_sequence(self, sequence):
        resolved_sequence = []

        for step in sequence:
            if isinstance(step, str) and "->" in step:
                left_part, right_part = step.rsplit("->", 1)
                left_part = left_part.strip()
                right_part = right_part.strip()

                if ":" in right_part:
                    component_name, target_params = right_part.split(":", 1)
                    component_name = component_name.strip()
                    target_params = target_params.strip()
                else:
                    component_name = right_part
                    target_params = ""

                import_ref = f"{left_part}->{component_name}"

                self._process_single_import(import_ref)

                resolved_step = f"{component_name}:{target_params}" if target_params else component_name
                resolved_sequence.append(resolved_step)

            elif isinstance(step, str):
                resolved_sequence.append(step)
            elif isinstance(step, dict):
                control_flow_type = step.get("control_flow_type")
                if control_flow_type == "branch":
                    if "condition" not in step or "if_true" not in step or "if_false" not in step:
                        raise ValueError("Branch must have 'condition', 'if_true', and 'if_false'.")
                    step["condition"] = self._resolve_condition(step["condition"])
                    step["if_true"] = self._resolve_automation_sequence(step.get("if_true", []))
                    step["if_false"] = self._resolve_automation_sequence(step.get("if_false", []))
                elif control_flow_type == "while":
                    if "body" not in step:
                        raise ValueError("While must have 'body'.")

                    if "condition" not in step and "end_condition" not in step:
                        raise ValueError("While must have either 'condition' or 'end_condition'.")

                    for key in ("condition", "start_condition", "end_condition"):
                        if key in step:
                            step[key] = self._resolve_condition(step[key])
                    step["body"] = self._resolve_automation_sequence(step.get("body", []))
                    
                elif control_flow_type == "for":
                    if "items" not in step or "body" not in step:
                        raise ValueError("For must have 'items' and 'body'.")
                    
                    step["items"] = step["items"]
                    step["body"] = self._resolve_automation_sequence(step.get("body", []))

                elif control_flow_type == "switch":
                    if "value" not in step or "cases" not in step:
                        raise ValueError("Switch must have 'value' and 'cases'")
                    
                    for case in step["cases"]:
                        if "case" not in case or "body" not in case:
                            raise ValueError("Each switch case must have 'case' and 'body'")
                    
                    step["value"] = step["value"]
                    step["cases"] = [{
                        "case": case["case"],
                        "body": self._resolve_automation_sequence(case.get("body", []))
                    } for case in step["cases"]]

                else:
                    raise ValueError(f"Unsupported control flow type: {control_flow_type}")
                resolved_sequence.append(step)
            else:
                raise ValueError(f"Unsupported step in sequence: {step}")

        return resolved_sequence

    def _iter_string_steps(self, sequence):
        for step in sequence or []:
            if isinstance(step, str):
                yield step
            elif isinstance(step, dict):
                for key in ("if_true", "if_false", "body"):
                    yield from self._iter_string_steps(step.get(key))
                for case in step.get("cases") or []:
                    if isinstance(case, dict):
                        yield from self._iter_string_steps(case.get("body"))

    def _validate_automation_steps(self) -> None:
        # A typo in a step name must fail when the system loads, not silently skip the step.
        problems = []
        for automation in self.automations.values():
            for step in self._iter_string_steps(automation.sequence):
                if "$" in step:
                    continue  # resolved from runtime variables when the step runs
                comp_name = automation._parse_automation_step_string(step)[0]
                if not self._component_exists(comp_name):
                    problems.append(f"automation '{automation.name}', step '{step}': unknown component '{comp_name}'")
        if problems:
            raise ValueError("Automation steps refer to components that do not exist:\n  " + "\n  ".join(problems))

    def _resolve_condition(self, condition):
        if isinstance(condition, bool):
            return condition
        elif isinstance(condition, str):
            # Conditions are evaluated from their string form when the step runs; a referenced
            # function is looked up now only so a missing one fails when the system loads.
            parsed = self.parser.parse_input_string(condition)
            if parsed["is_function"] and parsed["function_name"]:
                self._get_function_from_string(parsed["function_name"])
            return condition
        elif isinstance(condition, dict):
            return condition
        elif callable(condition):
            return condition
        else:
            raise ValueError(f"Unsupported condition type: {condition}")
    
    @_scoped_to_user_id
    def clear_message_history(self, user_id: Optional[str] = None):
        if not self._uid():
            return

        if self._history_mode_is_shared():
            uid = str(self._uid())
            with self._shared_history_lock:
                self._delete_shared_user_rows(uid)
                self._record_shared_history_write("clear", {"user_id": uid})
            self._delete_user_files(uid)
            return

        conn = self._get_user_db()
        with self._conn_lock(conn):
            cur = conn.cursor()
            cur.execute("DELETE FROM message_history")
            conn.commit()
        self._delete_user_files(self._uid())

    def _delete_shared_user_rows(self, uid: str) -> None:
        with self._shared_history_lock:
            for db_path in self._shared_history_db_paths_for_user(uid):
                self._forget_shared_history_users(db_path)
                conn = self._connect_history_db(db_path, self._shared_history_db_key(db_path))
                with self._conn_lock(conn):
                    cur = conn.cursor()
                    cur.execute("SELECT 1 FROM message_history WHERE user_id = ? LIMIT 1", (uid,))
                    if not cur.fetchone():
                        # Nothing to delete: leave the file untouched so it is not uploaded again.
                        continue
                    cur.execute("DELETE FROM message_history WHERE user_id = ?", (uid,))
                    cur.execute("SELECT COUNT(*) FROM message_history")
                    remaining = int(cur.fetchone()[0] or 0)
                    if remaining == 0:
                        cur.execute("DELETE FROM history_metadata WHERE key = 'closed_at'")
                        cur.execute(
                            "INSERT OR REPLACE INTO history_metadata (key, value) VALUES ('created_at', ?)",
                            (self._history_now_iso(),),
                        )
                    conn.commit()
                self._mark_shared_history_dirty(db_path)

    def _delete_user_files(self, user_id: str) -> None:
        # Files a user sent or produced are part of their history: clearing it must not leave them on disk.
        files_dir = os.path.join(self.files_folder, self._safe_user_id(user_id))
        shutil.rmtree(files_dir, ignore_errors=True)
        prefix = os.path.normcase(os.path.abspath(files_dir)) + os.sep
        for cached_path in list(self._file_cache):
            if os.path.normcase(os.path.abspath(cached_path)).startswith(prefix):
                self._file_cache.pop(cached_path, None)

    def clear_global_history(self) -> int:
        self._close_all_db_conns()
        os.makedirs(self.history_folder, exist_ok=True)

        cleared = 0
        cleared_users = set()
        for fname in os.listdir(self.history_folder):
            if not fname.endswith(".sqlite"):
                continue
            db_path = os.path.join(self.history_folder, fname)
            try:
                conn = sqlite3.connect(db_path, check_same_thread=False)
                cur = conn.cursor()
                self._migrate_history_schema(conn)
                if self._shared_history_sequence(db_path) is not None:
                    cur.execute("SELECT DISTINCT user_id FROM message_history")
                    cleared_users.update(str(row[0]) for row in cur.fetchall() if row[0])
                else:
                    cleared_users.add(fname[: -len(".sqlite")])
                cur.execute("DELETE FROM message_history")
                cur.execute("DELETE FROM history_metadata WHERE key = 'closed_at'")
                cur.execute(
                    "INSERT OR REPLACE INTO history_metadata (key, value) VALUES ('created_at', ?)",
                    (self._history_now_iso(),),
                )
                conn.commit()
                conn.close()
                cleared += 1
            except Exception:
                logger.exception(f"Error clearing history for DB: {db_path}")

        # The files those histories referenced go too: only each cleared user's own folder, never
        # the whole files_folder, which may be shared with other content (or be the project itself).
        for user_id in cleared_users:
            self._delete_user_files(user_id)
        return cleared

    def _is_wipeable_folder(self, path: str) -> bool:
        # A folder setting such as "." or ".." must never make a reset delete the project itself
        # (or a filesystem root).
        try:
            target = os.path.normcase(os.path.realpath(path))
            base = os.path.normcase(os.path.realpath(self.base_directory))
        except (TypeError, ValueError, OSError):
            return False
        if os.path.dirname(target) == target:
            return False
        try:
            return os.path.commonpath([target, base]) != target
        except ValueError:
            return True  # on another drive, so not the project or one of its parents

    def _wipe_folder(self, path: str, label: str) -> None:
        if not self._is_wipeable_folder(path):
            logger.error(
                f"[Manager] Not deleting the {label} folder {path}: it is the project directory, one of "
                "its parents or a filesystem root. Point it at a dedicated folder."
            )
            return
        try:
            shutil.rmtree(path, ignore_errors=True)
        except Exception:
            logger.exception(f"Failed to remove {label} folder.")

    def reset_system(self) -> None:
        self._close_all_db_conns()
        self._wipe_folder(self.history_folder, "history")
        self._wipe_folder(self.files_folder, "files")
        if hasattr(self, "logs_folder") and self.logs_folder:
            self._wipe_folder(self.logs_folder, "logs")

        os.makedirs(self.history_folder, exist_ok=True)
        os.makedirs(self.files_folder, exist_ok=True)
        if hasattr(self, "logs_folder") and self.logs_folder:
            os.makedirs(self.logs_folder, exist_ok=True)
            self._usage_log_path   = os.path.join(self.logs_folder, "usage.log")
            self._summary_log_path = os.path.join(self.logs_folder, "summary.log")
            if hasattr(self, "_lines_since_refresh"):
                self._lines_since_refresh = 0
        if hasattr(self, "_db_pool"):
            self._db_pool.clear()
        self._file_cache = _BoundedFileCache()
        logger.info("[Manager] System reset completed (history/, files/, logs/ wiped).")


    def escape_markdown(self, text: str) -> str:
        pattern = r'([_*\[\]\(\)~`>#\+\-=|{}\.!\\])'
        return re.sub(pattern, r'\\\1', text)
    
    def _is_block(self, obj):
        if not isinstance(obj, dict) or "type" not in obj:
            return False
        if obj.get("type") == "variable":
            return "key" in obj and "value" in obj
        return "content" in obj
    
    def _is_image_bytes(self, val):
        return isinstance(val, (bytes, bytearray)) and what(None, h=bytes(val)) in {
            "jpeg", "png", "gif", "bmp", "tiff", "webp", "heic", "avif"
        }

    def _is_valid_image_path(self, p):
        if not isinstance(p, str):
            return False
        mime, _ = mimetypes.guess_type(p)
        return mime and mime.startswith("image/") and os.path.isfile(p)

    def list_agents(self) -> list[str]:
        return sorted(self.agents.keys())

    def list_tools(self) -> list[str]:
        return sorted(self.tools.keys())

    def list_processes(self) -> list[str]:
        return sorted(self.processes.keys())

    def list_automations(self) -> list[str]:
        return sorted(self.automations.keys())

    def list_components(
        self, *, types: Optional[List[str]] = None,
        name_contains: Optional[str] = None,
        regex: Optional[str] = None
    ) -> list[str]:
        registries = []
        if not types:
            registries = [
                ("agent", self.agents),
                ("tool", self.tools),
                ("process", self.processes),
                ("automation", self.automations),
            ]
        else:
            m = {
                "agent": self.agents, "tool": self.tools,
                "process": self.processes, "automation": self.automations
            }
            registries = [(t, m[t]) for t in types if t in m]

        out = []
        for _t, reg in registries:
            for name in reg.keys():
                if name_contains and name_contains not in name:
                    continue
                if regex and not re.search(regex, name):
                    continue
                out.append(name)
        return sorted(out)

    def read(
        self,
        messages: Optional[Union[Dict, List[Dict]]] = None,
        user_id: Optional[str] = None,
        *,
        source: Optional[Union[str, List[str]]] = None,
        index: Optional[Union[int, tuple]] = -1,
        get_full_dict: bool = False,
        block_type: Optional[str] = None,
        block_index: Optional[Union[int, None]] = None
    ) -> Any:

        if source is not None and not isinstance(source, (str, list, tuple)):
            raise ValueError("source must be None, str or list/tuple of str.")
        if isinstance(source, (list, tuple)) and not all(isinstance(s, str) for s in source):
            raise ValueError("All elements of source must be str.")
        if block_type not in (None, "text", "image", "audio", "video", "document", "sticker", "variable"):
            raise ValueError("block_type must be None, 'text', 'image', 'audio', 'video', 'document', 'sticker' or 'variable'.")
        if block_index is not None and not isinstance(block_index, int):
            raise ValueError("block_index must be None or int.")
        if messages is not None and not isinstance(messages, (dict, list)):
            raise ValueError("messages must be None, dict or list[dict].")

        source_messages = []
        if messages is not None:
            source_messages = [messages] if isinstance(messages, dict) else list(messages)
        else:
            active_user = user_id or self._uid()
            if active_user:
                source_messages = self.get_messages(active_user)
        
        if not source_messages:
            return None

        source_messages = copy.deepcopy(source_messages)

        if source:
            sources_to_match = [source] if isinstance(source, str) else source
            source_messages = [msg for msg in source_messages if msg.get("source") in sources_to_match]

        selected_messages = []
        if index is None:
            selected_messages = source_messages
        elif isinstance(index, int):
            try:
                selected_messages = [source_messages[index]]
            except IndexError:
                return None
        elif isinstance(index, tuple) and len(index) == 2:
            start, end = index
            selected_messages = source_messages[start:end]
        
        if not selected_messages:
            return None

        if block_index is None and isinstance(index, int) and not get_full_dict:
            block_index = 0

        if block_type or block_index is not None:
            processed_messages = []
            for msg in selected_messages:
                original_blocks = msg.get("message", [])
                
                filtered_blocks = [b for b in original_blocks if b.get("type") == block_type] if block_type else original_blocks
                
                if block_index is not None and isinstance(block_index, int):
                    try:
                        final_blocks = [filtered_blocks[block_index]]
                    except IndexError:
                        final_blocks = []
                else:
                    final_blocks = filtered_blocks
                
                if final_blocks:
                    msg["message"] = final_blocks
                    processed_messages.append(msg)
            
            selected_messages = processed_messages

        if not selected_messages:
            return None

        if len(selected_messages) > 1:
            return selected_messages
        
        single_message = selected_messages[0]
        
        if get_full_dict:
            return single_message
        
        source = single_message.get("source")
        blocks = single_message.get("message", [])

        if not blocks:
            return source, [], []

        if block_index is not None and isinstance(block_index, int):
            target_block = blocks[0]
            block_content = target_block.get("content")
            if target_block.get("type") == "variable":
                block_content = {
                    "key": target_block.get("key"),
                    "value": target_block.get("value"),
                }
            
            if target_block.get("type") == "text" and isinstance(block_content, str):
                try:
                    block_content = json.loads(block_content)
                except (json.JSONDecodeError, TypeError):
                    pass
            
            return source, target_block.get("type"), block_content
        else:
            return source, blocks

    def _to_blocks(self, value, user_id=None, detail="auto"):
        if user_id is None:
            self.ensure_user()
            user_id = self._uid()

        if isinstance(value, list) and value and all(self._is_block(b) for b in value):
            return [
                self._normalize_variable_block(b, user_id) if b.get("type") == "variable" else b
                for b in value
            ]
        
        if isinstance(value, list):
            merged = []
            for item in value:
                merged.extend(self._to_blocks(item, user_id=user_id, detail=detail))
            return merged

        if self._is_block(value):
            if value.get("type") == "variable":
                return [self._normalize_variable_block(value, user_id)]
            return [value]

        if self._is_image_bytes(value):
            file_ref = self.save_file(bytes(value), user_id)
            return [{
                "type": "image",
                "content": {"kind": "file", "path": file_ref, "detail": detail}
            }]
        if self._is_valid_image_path(value):
            with open(value, "rb") as f:
                raw = f.read()
            file_ref = self.save_file(raw, user_id)
            return [{
                "type": "image",
                "content": {"kind": "file", "path": file_ref, "detail": detail}
            }]

        if isinstance(value, dict):
            data_copy = self._persist_non_json_values(value, user_id)
            return [{
                "type": "text",
                "content": data_copy
            }]

        return [{
            "type": "text",
            "content": str(value)
        }]
    
    def _first_text_block(self, blocks):
        for b in blocks:
            if b.get("type") == "text":
                return b["content"]
        return None

    def _blocks_as_tool_input(self, blocks):

        if isinstance(blocks, str):
            try:
                maybe = json.loads(blocks)
                if isinstance(maybe, list) and all(isinstance(b, dict) for b in maybe):
                    blocks = maybe
                else:
                    blocks = [{"type": "text", "content": blocks}]
            except json.JSONDecodeError:
                blocks = [{"type": "text", "content": blocks}]

        if not isinstance(blocks, list):
            raise ValueError("Tool input must be a list of blocks or JSON-encoded list")
        
        raw = self._first_text_block(blocks)
        if raw is None:
            raise ValueError("Input must contain at least one text block")
        
        if isinstance(raw, dict):
            return raw
        
        if isinstance(raw, str):
            try:
                obj = json.loads(raw)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
            return {"text_content": raw}

        return {"text_content": str(raw)}
    
    def get_key(self, name: str) -> Optional[str]:
        name = name.lower()

        variations = [
            name,
            f"{name}_api_key",
            f"{name}-api-key",
            f"{name}_key",
            f"{name}-key",
            f"{name}key",
        ]
        
        for var in variations:
            var_lower = var.lower()
            for key_in_file in self.api_keys:
                if key_in_file.lower() == var_lower:
                    return self.api_keys[key_in_file]

        for var in variations:
            value = os.environ.get(var)

            if value:
                return value
            
            env_var_name = var.upper().replace('-', '_')
            value = os.environ.get(env_var_name)
            if value:
                return value
        
        return None
    
    def _json_unwrap(self, value, max_depth: int = 3):
        cur = value
        for _ in range(max_depth):
            if not isinstance(cur, str):
                break
            s = cur.strip()
            if not s:
                break
            try:
                cur = json.loads(s)
            except Exception:
                break
        return cur
    
    def _block_to_plain_text(self, blk) -> str:
        if blk.get("type") != "text":
            return ""
        raw = blk.get("content")

        if isinstance(raw, dict):
            if "response" in raw and isinstance(raw["response"], str):
                return raw["response"]
            return json.dumps(raw, ensure_ascii=False, indent=2)
        if isinstance(raw, list):
            return json.dumps(raw, ensure_ascii=False, indent=2)

        val = self._json_unwrap(raw)
        if isinstance(val, dict):
            if "response" in val and isinstance(val["response"], str):
                return val["response"]
            return json.dumps(val, ensure_ascii=False, indent=2)
        if isinstance(val, list):
            return json.dumps(val, ensure_ascii=False, indent=2)
        return str(val)

    def start_telegram_bot(
        self, 
        telegram_token: str = None, 
        start_polling: bool = True,
        **kwargs
    ):
        bot_instance = TelegramBot(
            manager=self,
            telegram_token=telegram_token,
            **kwargs
        )

        if start_polling:
            bot_instance.start_polling()
            return None
        else:
            return bot_instance

    def start_whatsapp_bot(
        self,
        *,
        run_server: bool = True,
        host: str = "0.0.0.0",
        port: int = 5000,
        base_path: str = "/webhook",
        **kwargs
    ):
        bot_instance = WhatsappBot(
            manager=self,
            **kwargs
        )
        if run_server:
            bot_instance.run_server(host=host, port=port, base_path=base_path)
            return None
        else:
            return bot_instance

    @_scoped_to_user_id
    def stt(self, file_path, provider=None, model=None, user_id=None):
        if provider:
            provider = provider.lower()
        else:
            provider = ("groq" if self.get_key("groq")
                        else "openai" if self.get_key("openai")
                        else None)
        if not provider:
            raise ValueError("No supported STT provider API key found")

        if not model:
            model = {
                "groq":  "whisper-large-v3-turbo",
                "openai": "whisper-1"
            }[provider]

        if isinstance(file_path, str) and file_path.startswith("file:"):
            file_path = file_path[5:]

        def _audio_duration_sec(path: str):
            if path.startswith("file:"):
                path = path[5:]

            if not os.path.isfile(path):
                return None

            ext = os.path.splitext(path)[1].lower()
            if ext in (".wav", ".wave"):
                
                with wave.open(path, "rb") as w:
                    return w.getnframes() / w.getframerate()

            try:
                ffprobe = subprocess.run(
                    ["ffprobe", "-v", "error", "-select_streams", "a:0",
                    "-show_entries", "format=duration", "-of", "json", path],
                    capture_output=True, text=True, timeout=5)
                if ffprobe.returncode == 0:
                    j = json.loads(ffprobe.stdout)
                    dur = float(j["format"]["duration"])
                    if dur > 0:
                        return dur
            except Exception:
                pass

            try:
                from mutagen import File as mutagen_file
                m = mutagen_file(path)
                if m is not None and m.info.length:
                    return float(m.info.length)
            except Exception:
                pass

            return None


        seconds = _audio_duration_sec(file_path) or 60.0

        with open(file_path, "rb") as audio_file:
            if provider == "groq":
                transcript = self._transcribe_groq(audio_file, model)
            elif provider == "openai":
                transcript = self._transcribe_openai(audio_file, model)
            else:
                raise ValueError(f"Unsupported provider: {provider}")

        self._log_stt_call(provider, model, seconds, transcript)

        try:
            rate_pm = self._price_for_stt(provider, model)
            cost    = round(rate_pm * (seconds / 60.0), 6)
        except Exception:
            cost = 0.0

        try:
            self._log_if_enabled({
                "user":  user_id or self._uid(),
                "type":  "stt",
                "id":    f"{provider}:{model}",
                "seconds": seconds,
                "in_toks": 0,
                "out_toks": 0,
                "cost":  cost
            })
        except Exception as e:
            logger.warning(f"Could not log STT usage: {e}")

        return transcript

    def _transcribe_groq(self, audio_file, model):
        api_key = self.get_key("groq")
        if not api_key:
            raise ValueError("Groq API key not found")

        headers = {
            "Authorization": f"Bearer {api_key}",
        }

        files = {
            "file": audio_file,
            "model": (None, model)#,
            #"temperature": (None, "0"),
            #"response_format": (None, "json"),
            #"language": (None, "en")
        }

        response = requests.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers=headers,
            files=files, timeout=self.timeout
        )
        
        if response.status_code != 200:
            logger.error(f"Groq API Error: {response.text}")
            response.raise_for_status()
            
        return response.json().get("text", "")

    def _transcribe_openai(self, audio_file, model):
        api_key = self.get_key("openai")
        if not api_key:
            raise ValueError("OpenAI API key not found")

        headers = {
            "Authorization": f"Bearer {api_key}"
        }

        files = {
            "file": audio_file,
            "model": (None, model)
        }

        response = requests.post(
            "https://api.openai.com/v1/audio/transcriptions",
            headers=headers,
            files=files, timeout=self.timeout
        )
        
        if response.status_code != 200:
            raise ValueError(f"OpenAI API error: {response.text}")
        
        return response.json().get("text", "")

    def tts(
        self,
        text: str,
        voice: str,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        instruction: Optional[str] = None
    ) -> str:

        provider = (provider or "openai").lower()
        if provider == "openai":
            file_path = self._generate_tts_openai(text, voice, model, instruction)
        elif provider == "elevenlabs":
            file_path = self._generate_tts_elevenlabs(text, voice, model)
        else:
            raise ValueError(f"Unsupported TTS provider: {provider}")
        return file_path

    def _generate_tts_openai(
        self,
        text: str,
        voice: str,
        model: Optional[str],
        instruction: Optional[str]
    ) -> str:
        api_key = self.get_key("openai")
        if not api_key:
            raise ValueError("OpenAI API key not found.")
        if not model:
            model = "gpt-4o-mini-tts"
        
        url = "https://api.openai.com/v1/audio/speech"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        data = {
            "model": model,
            "input": text,
            "voice": voice.lower()
        }
        if instruction:
            data["instructions"] = instruction

        response = requests.post(url, headers=headers, json=data, timeout=self.timeout)
        response.raise_for_status()
        audio_bytes = response.content
        return self._save_tts_file(audio_bytes)

    def _generate_tts_elevenlabs(
        self,
        text: str,
        voice: str,
        model: Optional[str]
    ) -> str:
        api_key = self.get_key("elevenlabs")
        if not api_key:
            raise ValueError("ElevenLabs API key not found.")
        if not model:
            model = "eleven_multilingual_v2"
        
        voices_url = "https://api.elevenlabs.io/v1/voices"
        headers = {"xi-api-key": api_key}
        voices_response = requests.get(voices_url, headers=headers, timeout=self.timeout)
        voices_response.raise_for_status()
        voices_data = voices_response.json()
        voice_id = None
        for v in voices_data.get("voices", []):
            if v.get("name", "").lower() == voice.lower():
                voice_id = v.get("voice_id")
                break
        if not voice_id:
            raise ValueError(f"Voice '{voice}' not found in ElevenLabs voices.")
        
        tts_url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}?output_format=mp3_44100_128"
        payload = {
            "text": text,
            "model_id": model
        }
        headers = {
            "xi-api-key": api_key,
            "Content-Type": "application/json"
        }
        response = requests.post(tts_url, headers=headers, json=payload, timeout=self.timeout)
        response.raise_for_status()
        audio_bytes = response.content
        return self._save_tts_file(audio_bytes)

    def _save_tts_file(self, audio_bytes: bytes) -> str:
        # Kept with the user's other files, so clearing that user's history removes them too.
        uid = str(self._active_user_id() or self._uid() or "unknown")
        tts_folder = os.path.join(self.files_folder, self._safe_user_id(uid), "tts")
        os.makedirs(tts_folder, exist_ok=True)
        file_path = os.path.join(tts_folder, f"{uuid.uuid4().hex}.mp3")
        with open(file_path, "wb") as f:
            f.write(audio_bytes)
        return file_path
    
    def _close_all_db_conns(self):
        if hasattr(self, "_db_pool"):
            for _uid, conn in list(self._db_pool.items()):
                try:
                    conn.close()
                except Exception:
                    pass
            self._db_pool.clear()
        if hasattr(self, "_conn_locks"):
            self._conn_locks.clear()
        self._forget_shared_history_users()
        self._db_generation = getattr(self, "_db_generation", 0) + 1
        if hasattr(self, "_tls") and getattr(self._tls, "db_conn", None) is not None:
            self._tls.db_conn = None
