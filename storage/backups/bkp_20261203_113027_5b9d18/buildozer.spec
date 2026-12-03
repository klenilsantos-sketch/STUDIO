# ==============================================================================
# Nome do arquivo: buildozer.spec
# Caminho: /buildozer.spec
# Finalidade: Arquivo oficial de configuração do Buildozer para compilar o
#             projeto Python/Kivy em um pacote Android instalável (.apk / .aab).
# O que ele controla: Nome do app, pacote, versão, permissões Android,
#                     bibliotecas compiladas no APK e arquivos incluídos.
# Quais partes do aplicativo utilizam: Processo de compilação APK e
#                                      Gerenciador de Bibliotecas.
# ==============================================================================

[app]

# Título exibido abaixo do ícone no Android
title = STUDIO ANDROID CPU

# Nome interno do pacote (sem espaços ou caracteres especiais)
package.name = studioandroidcpu

# Domínio reverso identificador único do aplicativo no Android
package.domain = br.com.studioandroidcpu

# Diretório raiz contendo o código-fonte Python
source.dir = .

# Extensões de arquivos que devem ser empacotadas dentro do APK
source.include_exts = py,png,jpg,kv,atlas,json,md,txt

# Diretórios que não devem ser incluídos no APK final (como builds antigos)
source.exclude_dirs = tests,bin,.buildozer,node_modules,dist,src

# Versão inicial do aplicativo
version = 1.0.0

# Ponto de entrada principal (o Buildozer procura main.py na raiz ou configura entrypoint)
# Aqui definimos explicitamente o entrypoint para app/main.py
android.entrypoint = org.kivy.android.PythonActivity

# Bibliotecas compiladas diretamente dentro do APK para funcionar 100% offline
# Observação técnica: numpy, pillow e opencv exigem receitas nativas no python-for-android.
requirements = python3,kivy==2.3.0,pillow,numpy,opencv

# Orientação automática (sensor): permite retrato e paisagem preservando o estado
orientation = all

# Ativar modo de tela normal (não esconder barras do sistema Android)
fullscreen = 0

# Permissões Android mínimas necessárias apenas para ler e salvar fotos locais
# Não pedimos permissão de internet em tempo de execução porque o processamento é offline.
android.permissions = READ_EXTERNAL_STORAGE,WRITE_EXTERNAL_STORAGE,READ_MEDIA_IMAGES

# Versões mínimas e alvo da API do Android (compatível com aparelhos modernos)
android.api = 34
android.minapi = 24
android.ndk = 25b

# Arquiteturas de CPU suportadas na maioria dos smartphones Android
android.archs = arm64-v8a,armeabi-v7a

# Permitir backup gerenciado pelo aplicativo na pasta privada
android.allow_backup = True

[buildozer]

# Nível de detalhamento dos logs durante a compilação do APK (2 = completo)
log_level = 2

# Aviso se executado como usuário root
warn_on_root = 1
