"""Run the sealed Retail audit or restore and release unused SDK clients before Windows interpreter shutdown."""
import argparse
import atexit
import socket
import sys
from unittest.mock import patch


def release_idle_clients(hooks):
    if not hooks:
        return
    import litellm
    from litellm.llms.custom_httpx.async_client_cleanup import close_litellm_async_clients

    # An offline text replay creates HTTPX client objects on import but opens no
    # connections. Their ordinary async close completes without awaiting I/O.
    cleanup = close_litellm_async_clients()
    try:
        cleanup.send(None)
    except StopIteration:
        pass
    except Exception:
        return
    else:
        # An unexpected live resource needs the original asynchronous cleanup.
        return
    finally:
        cleanup.close()
    cache = getattr(litellm.in_memory_llm_clients_cache, "cache_dict", {})
    for handler in cache.values():
        client = getattr(handler, "client", None)
        if client is not None and not getattr(client, "is_closed", False):
            return
    base = getattr(litellm, "base_llm_aiohttp_handler", None)
    if any(getattr(base, field, None) is not None for field in ("client_session", "connector", "transport")):
        return
    # The upstream cleanup has completed and all cached clients are closed.
    # Calling its atexit wrapper again would create a loopback socket on Windows.
    for hook in hooks:
        atexit.unregister(hook)
    print("Offline SDK cleanup complete.", flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="action",required=True)
    for action in ("audit","restore"):
        cmd=commands.add_parser(action)
        cmd.add_argument("arm",choices=("native","verification"))
        if action=="audit":
            cmd.add_argument("--index",type=int,choices=range(40))
    component=commands.add_parser("component")
    component.add_argument("arm",choices=("moving_zip","write_priority","cancel_motive","write_preconditions"))
    args=parser.parse_args()
    original_register=atexit.register
    hooks=[]
    def register(fn, *pos, **kw):
        if (getattr(fn,"__module__","")=="litellm.llms.custom_httpx.async_client_cleanup"
                and getattr(fn,"__qualname__","")=="register_async_client_cleanup.<locals>.cleanup_wrapper"):
            hooks.append(fn)
        return original_register(fn,*pos,**kw)
    with patch.object(socket.socket,"connect",side_effect=AssertionError("Offline replay")), \
         patch.object(socket.socket,"connect_ex",side_effect=AssertionError("Offline replay")), \
         patch.object(atexit,"register",register):
        try:
            if args.action=="audit":
                import audit_retail
                audit_retail.audit(args.arm,args.index)
            elif args.action=="restore":
                import restore_check
                restore_check.restore(args.arm)
            else:
                import component_trial
                component_trial.evaluate(args.arm,True)
        finally:
            if sys.platform=="win32":
                release_idle_clients(hooks)


if __name__=="__main__":
    main()
