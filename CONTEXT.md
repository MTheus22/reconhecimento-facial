# Face Recognition System - Event Photo Search

Sistema MVP de reconhecimento facial para encontrar fotos de uma pessoa em eventos.

## Arquitetura

### Módulos Principais

**Face Recognition Service** (`src/services/face_service.py`)
- Wrapper para InspireFace SDK
- Detecta faces em imagens (suporta múltiplas faces)
- Extrai embeddings vetoriais de 512 dimensões
- Valida integridade dos embeddings

**Vector Database Service** (`src/services/database_service.py`)
- Gerencia Milvus Lite para armazenamento vetorial
- Cria e gerencia collection com auto-ID
- Realiza buscas de similaridade usando COSINE metric
- Suporta operações batch para performance

**Configuration** (`src/config.py`)
- Centraliza constantes e configurações
- Define caminhos de diretórios e database
- Parâmetros de embedding (dimensão 512, métrica COSINE)
- Thresholds e limites padrão

### Scripts Executáveis

**Index Photos** (`src/index_photos.py`)
- Processa imagens de eventos em lote
- Detecta todas as faces em cada imagem
- Armazena embeddings no Milvus com metadados (path, bbox, index)
- Suporta flag --clear para reset do database

**Search Person** (`src/search_person.py`)
- Recebe imagem query (1 face esperada)
- Extrai embedding da face
- Busca top-K faces similares no database
- Filtra resultados por threshold de similaridade
- Exibe resultados formatados com scores percentuais

**Main CLI** (`main.py`)
- Interface unificada para comandos
- Comandos: index, search, stats, help
- Gerencia fluxo entre scripts

## Uso

### Setup Inicial
```bash
# Instalar dependências
pip install -r requirements.txt

# Estrutura de diretórios criada automaticamente
event_photos/     # Adicionar fotos do evento aqui
query_photos/     # Adicionar fotos de consulta aqui
```

### Indexação
```bash
# Indexar fotos de eventos
python main.py index

# Reindexar (limpar database existente)
python main.py index --clear
```

### Busca
```bash
# Buscar pessoa (top 10, threshold 0.48)
python main.py search query_photos/person.jpg

# Customizar parâmetros
python main.py search query_photos/person.jpg --top-k 5 --threshold 0.6
```

### Estatísticas
```bash
python main.py stats
```

## Decisões Técnicas

**Embedding Dimension**: 512 (padrão InspireFace para modelos Pikachu/Megatron)

**Similarity Metric**: COSINE - normalizado, range 0-1, ideal para embeddings faciais normalizados

**Threshold Padrão**: 0.48 - recomendado pela documentação InspireFace para cosine similarity

**Database**: Milvus Lite - embedded mode, sem Docker, armazenamento em arquivo local

**Auto-ID**: Habilitado no Milvus para gerenciamento automático de IDs

**Batch Processing**: Suportado no indexing para melhor performance

**Error Handling**: Validação de embeddings, verificação de dimensões, tratamento de erros por imagem

## Metadados Armazenados

Para cada face detectada:
- `vector`: Embedding 512-d normalizado
- `image_path`: Caminho completo da imagem fonte
- `face_index`: Índice da face na imagem (0-based)
- `bbox`: Bounding box [x1, y1, x2, y2]

## Limitações Conhecidas MVP

- Query images devem conter apenas 1 face
- Event photos podem ter múltiplas faces
- Sem persistência de configurações
- Sem visualização de resultados (apenas paths)
- Threshold fixo (configurável via CLI)
- Sem suporte a webcam ou streaming

## Próximas Iterações

- Interface web para upload e visualização
- Crop e preview de faces detectadas
- Ajuste dinâmico de threshold
- Cache de embeddings já processados
- Suporte a múltiplos eventos/collections
- Métricas de performance e acurácia
