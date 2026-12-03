# ==============================================================================
# Nome do arquivo: main.py
# Caminho: /app/main.py
# Finalidade: Ponto de entrada principal do aplicativo Android STUDIO ANDROID CPU.
#             Executa a verificação prévia de integridade, garante o snapshot
#             original de backup e inicializa a tela principal diretamente.
#             Se uma atualização recente quebrar a importação ou abertura da UI,
#             este arquivo aciona automaticamente a recuperação para a última
#             versão estável antes de depender da própria tela com erro.
# O que ele controla: Ciclo de inicialização, tema do sistema e recuperação
#                     emergencial de código-fonte.
# Quais partes utilizam: Buildozer/Android (org.kivy.android.PythonActivity).
# Quais arquivos chama: app/backup_manager.py, app/ui_principal.py.
# Bibliotecas utilizadas: os, sys, traceback, kivy.
# ==============================================================================

import os
import sys
import traceback

# Garante que a raiz do projeto esteja no sys.path no Android e no desktop
RAIZ_PROJETO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RAIZ_PROJETO not in sys.path:
    sys.path.insert(0, RAIZ_PROJETO)

from app.backup_manager import GerenciadorBackups


def inicializar_com_protecao_recuperacao() -> None:
    """
    Nome e finalidade: inicializar_com_protecao_recuperacao — Garante que o
    snapshot original esteja protegido e tenta carregar a interface principal.
    Caso ocorra erro fatal na inicialização causado por código recém-editado,
    restaura automaticamente a última versão estável registrada e tenta reabrir.
    """
    backups = GerenciadorBackups(RAIZ_PROJETO)
    backups.garantir_snapshot_original()

    try:
        from kivy.app import App
        from app.ui_principal import TelaPrincipalStudio

        class StudioAndroidCpuApp(App):
            """
            Classe principal Kivy que abre diretamente na tela de edição sem
            animação de abertura, tutorial inicial ou telas intermediárias.
            """

            title = "STUDIO ANDROID CPU"

            def build(self) -> TelaPrincipalStudio:
                return TelaPrincipalStudio()

        StudioAndroidCpuApp().run()

    except Exception as erro_inicializacao:
        detalhes = traceback.format_exc()
        print("ERRO NA INICIALIZAÇÃO DETECTADO. Acionando recuperação automática...", file=sys.stderr)
        print(detalhes, file=sys.stderr)
        try:
            backups.recuperar_ultima_versao_estavel(motivo_erro=str(erro_inicializacao))
            from kivy.app import App
            from app.ui_principal import TelaPrincipalStudio

            class StudioAndroidCpuRecuperadoApp(App):
                title = "STUDIO ANDROID CPU (Recuperado)"

                def build(self) -> TelaPrincipalStudio:
                    return TelaPrincipalStudio()

            StudioAndroidCpuRecuperadoApp().run()
        except Exception as erro_rec:
            print(f"Falha irrecuperável durante o boot: {erro_rec}", file=sys.stderr)
            raise


if __name__ == "__main__":
    inicializar_com_protecao_recuperacao()
