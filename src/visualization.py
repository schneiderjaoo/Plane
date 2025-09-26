# -*- coding: utf-8 -*-
"""
Visualization Module - Gráficos e visualizações para análise dos dados de voos
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Tuple, Optional
import logging
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class FlightDataVisualizer:
    """
    Classe para criação de visualizações dos dados de voos
    """
    
    def __init__(self, style: str = 'seaborn-v0_8'):
        """
        Inicializa o visualizador
        
        Args:
            style: Estilo dos gráficos matplotlib
        """
        plt.style.use(style)
        
        # Configurações padrão
        self.figsize_default = (12, 8)
        self.figsize_wide = (15, 6)
        self.figsize_tall = (10, 12)
        
        # Paleta de cores
        self.colors = {
            'primary': '#2E86AB',
            'secondary': '#A23B72',
            'accent': '#F18F01',
            'success': '#C73E1D',
            'warning': '#F18F01',
            'danger': '#C73E1D'
        }
        
        self.color_palette = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A994E', '#577590']
        
    def plot_airport_ranking(self, airport_stats: pd.DataFrame, 
                           top_n: int = 15, save_path: str = None) -> plt.Figure:
        """
        Cria gráfico de ranking dos aeroportos por atrasos
        
        Args:
            airport_stats: DataFrame com estatísticas dos aeroportos
            top_n: Número de aeroportos a mostrar
            save_path: Caminho para salvar o gráfico
            
        Returns:
            Figure do matplotlib
        """
        logger.info(f"Criando gráfico de ranking de aeroportos (top {top_n})")
        
        # Selecionar top N aeroportos
        top_airports = airport_stats.head(top_n)
        
        # Criar subplot com dois gráficos
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # Gráfico 1: Número absoluto de atrasos
        bars1 = ax1.barh(range(len(top_airports)), top_airports['voos_atrasados'], 
                        color=self.color_palette[0], alpha=0.8)
        ax1.set_yticks(range(len(top_airports)))
        ax1.set_yticklabels(top_airports.index)
        ax1.set_xlabel('Número de Voos Atrasados')
        ax1.set_title('Top Aeroportos - Número Absoluto de Atrasos')
        ax1.grid(axis='x', alpha=0.3)
        
        # Adicionar valores nas barras
        for i, bar in enumerate(bars1):
            width = bar.get_width()
            ax1.text(width + width*0.01, bar.get_y() + bar.get_height()/2, 
                    f'{int(width):,}', ha='left', va='center', fontsize=9)
        
        # Gráfico 2: Percentual de atrasos
        bars2 = ax2.barh(range(len(top_airports)), top_airports['perc_atrasos'], 
                        color=self.color_palette[1], alpha=0.8)
        ax2.set_yticks(range(len(top_airports)))
        ax2.set_yticklabels(top_airports.index)
        ax2.set_xlabel('Percentual de Voos Atrasados (%)')
        ax2.set_title('Top Aeroportos - Percentual de Atrasos')
        ax2.grid(axis='x', alpha=0.3)
        
        # Adicionar valores nas barras
        for i, bar in enumerate(bars2):
            width = bar.get_width()
            ax2.text(width + width*0.01, bar.get_y() + bar.get_height()/2, 
                    f'{width:.1f}%', ha='left', va='center', fontsize=9)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Gráfico salvo em: {save_path}")
        
        return fig
    
    def plot_delay_evolution(self, evolution_data: pd.DataFrame,
                           metric: str = 'perc_atrasos',
                           airports: List[str] = None,
                           save_path: str = None) -> plt.Figure:
        """
        Cria gráfico de evolução temporal dos atrasos
        
        Args:
            evolution_data: DataFrame com dados de evolução
            metric: Métrica a plotar ('perc_atrasos', 'voos_atrasados')
            airports: Lista de aeroportos específicos (None para top 5)
            save_path: Caminho para salvar o gráfico
            
        Returns:
            Figure do matplotlib
        """
        logger.info("Criando gráfico de evolução temporal dos atrasos")
        
        # Identificar colunas
        airport_col = evolution_data.columns[0]  # Primeira coluna deve ser aeroporto
        year_col = evolution_data.columns[1]     # Segunda coluna deve ser ano
        
        # Selecionar aeroportos
        if airports is None:
            # Pegar top 5 aeroportos por volume total
            top_airports = (evolution_data.groupby(airport_col)[metric]
                          .mean().nlargest(5).index.tolist())
        else:
            top_airports = airports
        
        # Filtrar dados
        filtered_data = evolution_data[evolution_data[airport_col].isin(top_airports)]
        
        # Criar gráfico
        fig, ax = plt.subplots(figsize=self.figsize_default)
        
        # Plot para cada aeroporto
        for i, airport in enumerate(top_airports):
            airport_data = filtered_data[filtered_data[airport_col] == airport]
            airport_data = airport_data.sort_values(year_col)
            
            ax.plot(airport_data[year_col], airport_data[metric], 
                   marker='o', linewidth=2, markersize=6,
                   color=self.color_palette[i % len(self.color_palette)],
                   label=airport)
        
        ax.set_xlabel('Ano')
        ax.set_ylabel('Percentual de Atrasos (%)' if metric == 'perc_atrasos' 
                     else 'Número de Atrasos')
        ax.set_title('Evolução Temporal dos Atrasos por Aeroporto')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Gráfico salvo em: {save_path}")
        
        return fig
    
    def plot_general_trend(self, trend_data: pd.DataFrame, 
                         save_path: str = None) -> plt.Figure:
        """
        Cria gráfico de tendência geral dos atrasos
        
        Args:
            trend_data: DataFrame com dados temporais
            save_path: Caminho para salvar o gráfico
            
        Returns:
            Figure do matplotlib
        """
        logger.info("Criando gráfico de tendência geral")
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        years = trend_data.index
        
        # Gráfico 1: Percentual de atrasos
        ax1.plot(years, trend_data['perc_atrasos'], 
                marker='o', linewidth=3, markersize=8,
                color=self.colors['primary'])
        
        # Linha de tendência
        z = np.polyfit(years, trend_data['perc_atrasos'], 1)
        p = np.poly1d(z)
        ax1.plot(years, p(years), "--", color=self.colors['danger'], alpha=0.8, linewidth=2)
        
        ax1.set_ylabel('Percentual de Atrasos (%)')
        ax1.set_title('Tendência Geral - Percentual de Atrasos')
        ax1.grid(True, alpha=0.3)
        
        # Gráfico 2: Volume total de voos
        ax2.bar(years, trend_data['total_voos'], 
               color=self.colors['secondary'], alpha=0.7)
        ax2.set_xlabel('Ano')
        ax2.set_ylabel('Total de Voos')
        ax2.set_title('Volume Total de Voos por Ano')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Gráfico salvo em: {save_path}")
        
        return fig
    
    def plot_weekday_analysis(self, weekday_data: pd.DataFrame,
                            save_path: str = None) -> plt.Figure:
        """
        Cria gráfico de análise por dia da semana
        
        Args:
            weekday_data: DataFrame com análise por dia da semana
            save_path: Caminho para salvar o gráfico
            
        Returns:
            Figure do matplotlib
        """
        logger.info("Criando gráfico de análise por dia da semana")
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Gráfico 1: Resumo geral por dia da semana
        if 'resumo_geral' in weekday_data:
            summary = weekday_data['resumo_geral'].sort_index()
            
            bars = ax1.bar(summary['nome_dia'], summary['perc_atrasos'],
                          color=self.color_palette[0], alpha=0.8)
            ax1.set_ylabel('Percentual de Atrasos (%)')
            ax1.set_title('Atrasos por Dia da Semana - Resumo Geral')
            ax1.tick_params(axis='x', rotation=45)
            ax1.grid(axis='y', alpha=0.3)
            
            # Adicionar valores nas barras
            for bar in bars:
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                        f'{height:.1f}%', ha='center', va='bottom')
        
        # Gráfico 2: Evolução por ano (heatmap)
        if 'por_ano' in weekday_data:
            yearly_data = weekday_data['por_ano']
            
            # Pivot para heatmap
            pivot_data = yearly_data.pivot_table(
                values='perc_atrasos',
                index='nome_dia',
                columns='ano',
                fill_value=0
            )
            
            # Reordenar dias da semana
            day_order = ['Segunda', 'Terça', 'Quarta', 'Quinta', 'Sexta', 'Sábado', 'Domingo']
            pivot_data = pivot_data.reindex([day for day in day_order if day in pivot_data.index])
            
            im = ax2.imshow(pivot_data.values, cmap='YlOrRd', aspect='auto')
            ax2.set_xticks(range(len(pivot_data.columns)))
            ax2.set_xticklabels(pivot_data.columns)
            ax2.set_yticks(range(len(pivot_data.index)))
            ax2.set_yticklabels(pivot_data.index)
            ax2.set_title('Heatmap - Atrasos por Dia da Semana e Ano')
            
            # Colorbar
            cbar = plt.colorbar(im, ax=ax2)
            cbar.set_label('Percentual de Atrasos (%)')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Gráfico salvo em: {save_path}")
        
        return fig
    
    def plot_time_period_analysis(self, period_data: pd.DataFrame,
                                save_path: str = None) -> plt.Figure:
        """
        Cria gráfico de análise por período do dia
        
        Args:
            period_data: DataFrame com análise por período
            save_path: Caminho para salvar o gráfico
            
        Returns:
            Figure do matplotlib
        """
        logger.info("Criando gráfico de análise por período do dia")
        
        fig, ax = plt.subplots(figsize=self.figsize_default)
        
        if 'resumo_geral' in period_data:
            summary = period_data['resumo_geral']
            
            # Ordenar períodos logicamente
            period_order = ['madrugada', 'manha', 'tarde', 'noite']
            summary = summary.reindex([p for p in period_order if p in summary.index])
            
            # Gráfico de barras com cores diferentes para cada período
            colors = [self.color_palette[i] for i in range(len(summary))]
            bars = ax.bar(summary.index, summary['perc_atrasos'], 
                         color=colors, alpha=0.8)
            
            ax.set_ylabel('Percentual de Atrasos (%)')
            ax.set_title('Atrasos por Período do Dia')
            ax.grid(axis='y', alpha=0.3)
            
            # Adicionar valores nas barras
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                       f'{height:.1f}%', ha='center', va='bottom', fontweight='bold')
            
            # Adicionar número de voos como texto
            for i, (period, row) in enumerate(summary.iterrows()):
                ax.text(i, row['perc_atrasos']/2, f"{row['total_voos']:,}\nvoos",
                       ha='center', va='center', fontsize=10, 
                       color='white', fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Gráfico salvo em: {save_path}")
        
        return fig
    
    def plot_airline_ranking(self, airline_data: pd.DataFrame,
                           top_n: int = 10, save_path: str = None) -> plt.Figure:
        """
        Cria gráfico de ranking das companhias aéreas
        
        Args:
            airline_data: DataFrame com dados das companhias
            top_n: Número de companhias a mostrar
            save_path: Caminho para salvar o gráfico
            
        Returns:
            Figure do matplotlib
        """
        logger.info(f"Criando gráfico de ranking de companhias aéreas (top {top_n})")
        
        if 'resumo_geral' in airline_data:
            summary = airline_data['resumo_geral'].head(top_n)
        else:
            summary = airline_data.head(top_n)
        
        fig, ax = plt.subplots(figsize=self.figsize_default)
        
        # Gráfico de barras horizontais
        bars = ax.barh(range(len(summary)), summary['perc_atrasos'],
                      color=self.color_palette[1], alpha=0.8)
        
        ax.set_yticks(range(len(summary)))
        ax.set_yticklabels(summary.index)
        ax.set_xlabel('Percentual de Atrasos (%)')
        ax.set_title('Ranking de Companhias Aéreas por Percentual de Atrasos')
        ax.grid(axis='x', alpha=0.3)
        
        # Adicionar valores e volume de voos
        for i, (airline, row) in enumerate(summary.iterrows()):
            width = row['perc_atrasos']
            ax.text(width + width*0.01, i, f"{width:.1f}%", 
                   ha='left', va='center', fontweight='bold')
            ax.text(width/2, i, f"{row['total_voos']:,} voos", 
                   ha='center', va='center', color='white', fontsize=9)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Gráfico salvo em: {save_path}")
        
        return fig
    
    def plot_delay_distribution(self, df: pd.DataFrame, delay_col: str = 'atraso_horas',
                              save_path: str = None) -> plt.Figure:
        """
        Cria gráfico de distribuição dos atrasos
        
        Args:
            df: DataFrame com dados de voos
            delay_col: Nome da coluna com atraso em horas
            save_path: Caminho para salvar o gráfico
            
        Returns:
            Figure do matplotlib
        """
        logger.info("Criando gráfico de distribuição dos atrasos")
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # Filtrar apenas voos com atraso
        delayed_flights = df[df[delay_col] > 0]
        
        # Gráfico 1: Histograma
        ax1.hist(delayed_flights[delay_col], bins=50, color=self.colors['primary'], 
                alpha=0.7, edgecolor='black')
        ax1.set_xlabel('Atraso (horas)')
        ax1.set_ylabel('Frequência')
        ax1.set_title('Distribuição dos Atrasos')
        ax1.grid(True, alpha=0.3)
        
        # Gráfico 2: Box plot
        ax2.boxplot(delayed_flights[delay_col], vert=True, patch_artist=True,
                   boxprops=dict(facecolor=self.colors['secondary'], alpha=0.7))
        ax2.set_ylabel('Atraso (horas)')
        ax2.set_title('Box Plot - Distribuição dos Atrasos')
        ax2.grid(True, alpha=0.3)
        
        # Gráfico 3: Percentuais por categoria
        if 'categoria_atraso' in df.columns:
            category_counts = df['categoria_atraso'].value_counts()
            ax3.pie(category_counts.values, labels=category_counts.index, 
                   autopct='%1.1f%%', colors=self.color_palette[:len(category_counts)])
            ax3.set_title('Distribuição por Categoria de Atraso')
        
        # Gráfico 4: Estatísticas descritivas (texto)
        ax4.axis('off')
        stats_text = f"""
        ESTATÍSTICAS DOS ATRASOS
        
        Total de voos: {len(df):,}
        Voos atrasados: {len(delayed_flights):,}
        Percentual de atrasos: {(len(delayed_flights)/len(df)*100):.1f}%
        
        ATRASOS (apenas voos atrasados):
        Média: {delayed_flights[delay_col].mean():.2f}h
        Mediana: {delayed_flights[delay_col].median():.2f}h
        Desvio padrão: {delayed_flights[delay_col].std():.2f}h
        Máximo: {delayed_flights[delay_col].max():.2f}h
        
        PERCENTIS:
        25%: {delayed_flights[delay_col].quantile(0.25):.2f}h
        75%: {delayed_flights[delay_col].quantile(0.75):.2f}h
        90%: {delayed_flights[delay_col].quantile(0.90):.2f}h
        95%: {delayed_flights[delay_col].quantile(0.95):.2f}h
        """
        ax4.text(0.1, 0.9, stats_text, transform=ax4.transAxes, fontsize=12,
                verticalalignment='top', fontfamily='monospace')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Gráfico salvo em: {save_path}")
        
        return fig
    
    def create_interactive_dashboard(self, analysis_results: Dict) -> Dict:
        """
        Cria dashboard interativo com Plotly
        
        Args:
            analysis_results: Resultados das análises
            
        Returns:
            Dicionário com gráficos Plotly
        """
        logger.info("Criando dashboard interativo")
        
        dashboard = {}
        
        # Gráfico 1: Ranking de aeroportos (interativo)
        if 'airport_ranking' in analysis_results:
            airport_data = analysis_results['airport_ranking'].head(15)
            
            fig_airports = go.Figure()
            fig_airports.add_trace(go.Bar(
                y=airport_data.index,
                x=airport_data['perc_atrasos'],
                orientation='h',
                name='% Atrasos',
                text=[f"{val:.1f}%" for val in airport_data['perc_atrasos']],
                textposition='outside'
            ))
            
            fig_airports.update_layout(
                title='Top 15 Aeroportos - Percentual de Atrasos',
                xaxis_title='Percentual de Atrasos (%)',
                yaxis_title='Aeroporto',
                height=600
            )
            
            dashboard['airport_ranking'] = fig_airports
        
        # Gráfico 2: Tendência temporal
        if 'general_trend' in analysis_results:
            trend_data = analysis_results['general_trend']['dados_temporais']
            
            fig_trend = go.Figure()
            fig_trend.add_trace(go.Scatter(
                x=trend_data.index,
                y=trend_data['perc_atrasos'],
                mode='lines+markers',
                name='% Atrasos',
                line=dict(width=3)
            ))
            
            fig_trend.update_layout(
                title='Tendência Geral dos Atrasos',
                xaxis_title='Ano',
                yaxis_title='Percentual de Atrasos (%)',
                height=400
            )
            
            dashboard['trend'] = fig_trend
        
        logger.info("Dashboard interativo criado")
        return dashboard
    
    def save_all_visualizations(self, analysis_results: Dict, 
                              output_dir: str = 'results/') -> None:
        """
        Salva todas as visualizações
        
        Args:
            analysis_results: Resultados das análises
            output_dir: Diretório de saída
        """
        logger.info(f"Salvando todas as visualizações em: {output_dir}")
        
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Salvar gráficos estáticos
        if 'airport_ranking' in analysis_results:
            self.plot_airport_ranking(
                analysis_results['airport_ranking'],
                save_path=os.path.join(output_dir, 'airport_ranking.png')
            )
        
        if 'general_trend' in analysis_results:
            self.plot_general_trend(
                analysis_results['general_trend']['dados_temporais'],
                save_path=os.path.join(output_dir, 'general_trend.png')
            )
        
        if 'weekday_analysis' in analysis_results:
            self.plot_weekday_analysis(
                analysis_results['weekday_analysis'],
                save_path=os.path.join(output_dir, 'weekday_analysis.png')
            )
        
        if 'period_analysis' in analysis_results:
            self.plot_time_period_analysis(
                analysis_results['period_analysis'],
                save_path=os.path.join(output_dir, 'period_analysis.png')
            )
        
        if 'airline_analysis' in analysis_results:
            self.plot_airline_ranking(
                analysis_results['airline_analysis'],
                save_path=os.path.join(output_dir, 'airline_ranking.png')
            )
        
        logger.info("Todas as visualizações foram salvas") 