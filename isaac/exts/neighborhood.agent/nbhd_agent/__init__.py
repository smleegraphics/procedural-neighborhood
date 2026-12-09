"""Kit extension neighborhood.agent (python module nbhd_agent). channel.py is pure Python; the rest needs Kit."""
try:
    from .extension import AgentExtension  # noqa: F401  (Kit imports this to find the IExt)
except ImportError:                          # outside Kit (the Mac's tests import nbhd_agent.channel only)
    pass
