# ==============================================================================
# Nome do arquivo: backup_manager.py
# Caminho: /app/backup_manager.py
# Finalidade: Gerenciar backups separados e restauração segura do código-fonte,
#             motor, funções, interfaces, configurações e dependências do
#             STUDIO ANDROID CPU, além do ponto de recuperação de inicialização.
# O que ele controla:
#   - Criação de backups manuais e automáticos por categoria
#   - Registro de data, hora, categoria, resumo do que foi alterado e versão
#   - Restauração de arquivo único, função, interface, motor ou app completo
#   - Manutenção de ponto estável de recuperação para proteger contra falhas
#     que impeçam a abertura do aplicativo.
# Quais partes do aplicativo utilizam esse arquivo:
#   - app/customization_center.py
#   - app/function_creator.py
#   - app/main.py (recuperação segura antes da abertura da tela principal)
# Bibliotecas utilizadas: hashlib, json, os, shutil, time, uuid, typing.
# ==============================================================================

import hashlib
import json
import os
import shutil
import time
import uuid
from typing import Any, Dict, List, Optional


CATEGORIAS_BACKUP: Dict[str, List[str]] = {
    "principal": ["app/main.py", "app/__init__.py"],
    "motor": [
        "engine/__init__.py",
        "engine/age_engine.py",
        "engine/age_model.py",
        "engine/segmentation.py",
        "engine/facial_rejuvenation.py",
        "engine/skin_reconstruction.py",
        "engine/hair_engine.py",
        "engine/body_proportions.py",
        "engine/detail_reconstruction.py",
        "engine/quality_evaluator.py",
        "engine/local_ai_bridge.py",
    ],
    "funcoes": [
        "app/engines_manager.py",
        "app/masks_manager.py",
        "app/joints_manager.py",
        "app/reports_manager.py",
        "app/history_manager.py",
        "app/customization_center.py",
        "app/function_creator.py",
        "app/backup_manager.py",
        "app/library_manager.py",
        "app/zip_exporter.py",
    ],
    "interfaces": ["app/ui_principal.py"],
    "configuracoes": [
        "models/anatomical_definitions.py",
        "models/age_profiles_generator.py",
        "models/age_profiles.json",
        "models/local_ai/README.md",
        "storage/app_settings.json",
        "storage/engines_config.json",
        "storage/functions_registry.json",
    ],
    "dependencias": ["requirements.txt", "buildozer.spec"],
}


class GerenciadorBackups:
    """
    Controlador completo de backups versionados e restauração controlada.
    """

    def __init__(self, raiz_projeto: Optional[str] = None) -> None:
        self.raiz = raiz_projeto or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.dir_backups = os.path.join(self.raiz, "storage", "backups")
        self.arquivo_indice = os.path.join(self.dir_backups, "index.json")
        self.arquivo_recuperacao = os.path.join(self.raiz, "storage", "recovery_manifest.json")
        os.makedirs(self.dir_backups, exist_ok=True)

        if not os.path.exists(self.arquivo_indice):
            self._salvar_indice([])
        if not os.path.exists(self.arquivo_recuperacao):
            self._salvar_json(
                self.arquivo_recuperacao,
                {
                    "ultima_versao_estavel_id": None,
                    "atualizado_em": None,
                    "arquivos_protegidos": [],
                    "ultimo_erro_boot": None,
                },
            )

    def _carregar_json(self, caminho: str, padrao: Any) -> Any:
        if not os.path.exists(caminho):
            return padrao
        with open(caminho, "r", encoding="utf-8") as arq:
            return json.load(arq)

    def _salvar_json(self, caminho: str, dados: Any) -> None:
        os.makedirs(os.path.dirname(caminho), exist_ok=True)
        with open(caminho, "w", encoding="utf-8") as arq:
            json.dump(dados, arq, ensure_ascii=False, indent=2)

    def _carregar_indice(self) -> List[Dict[str, Any]]:
        dados = self._carregar_json(self.arquivo_indice, [])
        return dados if isinstance(dados, list) else []

    def _salvar_indice(self, registros: List[Dict[str, Any]]) -> None:
        self._salvar_json(self.arquivo_indice, registros)

    def _calcular_hash_arquivo(self, caminho_abs: str) -> str:
        with open(caminho_abs, "rb") as arq:
            return hashlib.sha256(arq.read()).hexdigest()[:12]

    def _resolver_caminho_seguro(self, caminho_rel: str) -> str:
        """
        Garante que nenhum caminho saia de dentro da raiz do projeto.
        """
        normalizado = caminho_rel.replace("\\", "/").lstrip("/")
        destino = os.path.realpath(os.path.join(self.raiz, normalizado))
        raiz_real = os.path.realpath(self.raiz)
        if not (destino == raiz_real or destino.startswith(raiz_real + os.sep)):
            raise PermissionError(f"Caminho fora dos limites do projeto: {caminho_rel}")
        return destino

    def criar_backup(
        self,
        categoria: str,
        motivo: str,
        arquivos_especificos: Optional[List[str]] = None,
        origem: str = "manual",
        marcar_como_estavel: bool = False,
    ) -> Dict[str, Any]:
        """
        Nome e finalidade: criar_backup — Cria uma cópia versionada dos arquivos
        da categoria escolhida (ou lista específica de arquivos) em storage/backups/.
        """
        if categoria not in CATEGORIAS_BACKUP and categoria != "completo":
            raise ValueError(f"Categoria de backup inválida: {categoria}")

        if arquivos_especificos:
            lista_arquivos = arquivos_especificos
        elif categoria == "completo":
            lista_arquivos = sorted({arq for grupo in CATEGORIAS_BACKUP.values() for arq in grupo})
        else:
            lista_arquivos = CATEGORIAS_BACKUP[categoria]

        backup_id = f"bkp_{time.strftime('%Y%m%d_%H%M%S')}_{str(uuid.uuid4())[:6]}"
        pasta_backup = os.path.join(self.dir_backups, backup_id)
        os.makedirs(pasta_backup, exist_ok=True)

        arquivos_salvos: List[Dict[str, Any]] = []
        for rel in lista_arquivos:
            rel_limpo = rel.replace("\\", "/").lstrip("/")
            origem_abs = self._resolver_caminho_seguro(rel_limpo)
            if os.path.exists(origem_abs) and os.path.isfile(origem_abs):
                destino_abs = os.path.join(pasta_backup, rel_limpo)
                os.makedirs(os.path.dirname(destino_abs), exist_ok=True)
                shutil.copy2(origem_abs, destino_abs)
                arquivos_salvos.append(
                    {
                        "caminho": rel_limpo,
                        "sha256": self._calcular_hash_arquivo(origem_abs),
                        "tamanho_bytes": os.path.getsize(origem_abs),
                    }
                )

        registro = {
            "id": backup_id,
            "categoria": categoria,
            "origem": origem,  # 'manual' | 'automatico' | 'inicial_original'
            "motivo": motivo,
            "criado_em": time.strftime("%Y-%m-%d %H:%M:%S"),
            "arquivos": arquivos_salvos,
        }

        indice = self._carregar_indice()
        indice.append(registro)
        self._salvar_indice(indice)

        if marcar_como_estavel:
            self._salvar_json(
                self.arquivo_recuperacao,
                {
                    "ultima_versao_estavel_id": backup_id,
                    "atualizado_em": registro["criado_em"],
                    "arquivos_protegidos": [a["caminho"] for a in arquivos_salvos],
                    "ultimo_erro_boot": None,
                },
            )

        return registro

    def garantir_snapshot_original(self) -> Optional[Dict[str, Any]]:
        """
        Cria um backup inicial imutável ('inicial_original') caso ainda não exista,
        permitindo sempre restaurar o código original do aplicativo.
        """
        indice = self._carregar_indice()
        for item in indice:
            if item.get("origem") == "inicial_original":
                return item
        return self.criar_backup(
            categoria="completo",
            motivo="Snapshot original preservado na inicialização do sistema",
            origem="inicial_original",
            marcar_como_estavel=True,
        )

    def listar_backups(self, categoria: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Retorna os backups armazenados do mais recente para o mais antigo.
        """
        indice = self._carregar_indice()
        if categoria:
            indice = [i for i in indice if i.get("categoria") == categoria]
        return list(reversed(indice))

    def restaurar_backup(
        self,
        backup_id: str,
        caminho_arquivo_unico: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Nome e finalidade: restaurar_backup — Restaura todos os arquivos de um
        backup escolhido ou apenas um arquivo/função específica.
        Antes de restaurar, gera um backup automático de segurança do estado atual.
        """
        indice = self._carregar_indice()
        alvo = next((item for item in indice if item.get("id") == backup_id), None)
        if not alvo:
            raise KeyError(f"Backup não encontrado: {backup_id}")

        pasta_backup = os.path.join(self.dir_backups, backup_id)
        if not os.path.isdir(pasta_backup):
            raise FileNotFoundError(f"Diretório físico do backup ausente: {backup_id}")

        arquivos_a_restaurar = alvo.get("arquivos", [])
        if caminho_arquivo_unico:
            rel_alvo = caminho_arquivo_unico.replace("\\", "/").lstrip("/")
            arquivos_a_restaurar = [a for a in arquivos_a_restaurar if a["caminho"] == rel_alvo]
            if not arquivos_a_restaurar:
                raise KeyError(f"Arquivo '{rel_alvo}' não existe dentro do backup {backup_id}.")

        # Backup preventivo antes de sobrescrever
        self.criar_backup(
            categoria=alvo.get("categoria", "completo"),
            motivo=f"Backup preventivo antes de restaurar {backup_id}",
            arquivos_especificos=[a["caminho"] for a in arquivos_a_restaurar],
            origem="automatico",
        )

        restaurados: List[str] = []
        for info in arquivos_a_restaurar:
            rel = info["caminho"]
            src = os.path.join(pasta_backup, rel)
            dst = self._resolver_caminho_seguro(rel)
            if os.path.exists(src):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(src, dst)
                restaurados.append(rel)

        return {
            "backup_restaurado": backup_id,
            "arquivos_restaurados": restaurados,
            "restaurado_em": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

    def recuperar_ultima_versao_estavel(self, motivo_erro: str) -> Dict[str, Any]:
        """
        Acionado automaticamente se uma alteração impedir a inicialização do app.
        """
        manifesto = self._carregar_json(self.arquivo_recuperacao, {})
        estavel_id = manifesto.get("ultima_versao_estavel_id")
        if not estavel_id:
            raise RuntimeError("Nenhuma versão estável registrada para recuperação automática.")

        resultado = self.restaurar_backup(estavel_id)
        manifesto["ultimo_erro_boot"] = {
            "motivo": motivo_erro,
            "recuperado_em": time.strftime("%Y-%m-%d %H:%M:%S"),
            "backup_aplicado": estavel_id,
        }
        self._salvar_json(self.arquivo_recuperacao, manifesto)
        return resultado
