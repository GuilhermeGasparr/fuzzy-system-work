# Avaliação de Sistemas Fuzzy: vazão de saída de uma caldeira

Implementação em Python de dois sistemas de inferência fuzzy que estimam a **vazão de saída de uma caldeira** (0–3 m³/s) a partir da **temperatura** (800–1200 ºC) e da **pressão** (4–12 atm), com a avaliação dos itens (a) a (j) do enunciado.

- **Sistema A:** Mamdani clássico (E = mínimo, implicação = mínimo, agregação = máximo, defuzzificação = centróide).
- **Sistema B:** Larsen / FLS de Mendel (E = produto, implicação = produto, defuzzificação = height).

## Requisitos

- Python 3.8 ou superior
- NumPy
- Matplotlib

Não há outras dependências.

## Como rodar

### 1. Obter o código

```bash
git clone https://github.com/GuilhermeGasparr/fuzzy-system-work.git
cd fuzzy-system-work
```

### 2. (Opcional, recomendado) Criar um ambiente virtual

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Windows (Prompt de Comando):

```bat
python -m venv .venv
.venv\Scripts\activate.bat
```

### 3. Instalar as dependências

```bash
pip install numpy matplotlib
```

### 4. Executar

Na pasta onde está o arquivo `fuzzy_caldeira.py`:

```bash
python fuzzy_caldeira.py
```

No Linux/macOS, se `python` não for encontrado, use `python3 fuzzy_caldeira.py`.

## Escolher a pasta de saída (opcional)

Por padrão, os resultados são gerados na pasta do projeto. Para escolher outra pasta, defina a variável de ambiente `OUT_DIR`.

Linux / macOS:

```bash
OUT_DIR=saida python fuzzy_caldeira.py
```

Windows (PowerShell):

```powershell
$env:OUT_DIR = "saida"
python fuzzy_caldeira.py
```

Windows (Prompt de Comando):

```bat
set OUT_DIR=saida
python fuzzy_caldeira.py
```

## O que é gerado

| Arquivo | Conteúdo |
| --- | --- |
| `resultados.json` | Todos os números usados no relatório |
| `matriz_A_10x10.csv` | Matriz 10×10 de vazão do Sistema A (4 casas decimais) |
| `matriz_B_10x10.csv` | Matriz 10×10 de vazão do Sistema B (4 casas decimais) |
| `resultados/figuras/` | As 10 figuras do relatório |

Nas matrizes, as linhas são a temperatura e as colunas são a pressão.

## Estrutura do código

- `trapmf`, `trimf`, `gaussmf`: funções de pertinência (trapezoidal, triangular e gaussiana), vetorizadas em NumPy.
- `SistemaFuzzy.prever`: máquina de inferência. A classe recebe a t-norma do E, a implicação, a agregação e o defuzzificador.
- `sistema_A` e `sistema_B`: configurações dos dois sistemas.
- Uma função de análise por item: erro relativo, superfície, matriz 10×10, interpolação, operadores alternativos, defuzzificadores alternativos, monotonicidade, estabilidade e robustez fora do universo.

## Problemas comuns

- **`ModuleNotFoundError: No module named 'numpy'` (ou `matplotlib`):** rode `pip install numpy matplotlib` com o ambiente virtual ativado.
- **O PowerShell bloqueia a ativação do ambiente virtual:** rode `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` e tente de novo.
- **Erro ao abrir janelas de gráfico em servidor sem interface gráfica:** defina `MPLBACKEND=Agg` antes de rodar. As figuras são salvas em arquivo de qualquer forma.
