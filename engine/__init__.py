# ==============================================================================
# Nome do arquivo: __init__.py
# Caminho: /engine/__init__.py
# Finalidade: Inicializar o pacote "engine", que contém o controlador principal
#             (age_engine.py) e o executor geométrico/matemático (age_model.py).
# O que ele controla: Exposição da função pública generate_age_image.
# Quais partes utilizam: app/ui_principal.py e tests/test_studio_cpu.py.
# ==============================================================================

from engine.age_engine import generate_age_image

__all__ = ["generate_age_image"]
