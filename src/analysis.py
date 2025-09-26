# -*- coding: utf-8 -*-
"""
Analysis Module - Análises estatísticas dos dados de voos
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from datetime import datetime
import warnings
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class FlightDelayAnalyzer:
    """
    Classe principal para análises de atrasos em voos
    """
    
    def __init__(self):
        self.data = None
        self.analysis_results = {}
        
    def load_data(self, df: pd.DataFrame) -> None:
        """
        Carrega dados para análise
        
        Args:
            df: DataFrame com dados de voos processados
        """
        self.data = df.copy()
        logger.info(f"Dados carregados para análise: {len(self.data)} registros")
    
    def airport_delay_ranking(self, delay_col: str = 'tem_atraso', 
                            airport_col: str = 'airport_origin') -> pd.DataFrame:
        """
        Analisa aeroportos com mais atrasos
        
        Args:
            delay_col: Nome da coluna que indica atraso
            airport_col: Nome da coluna com código do aeroporto
            
        Returns:
            DataFrame com ranking de aeroportos por atrasos
        """
        logger.info("Analisando ranking de aeroportos por atrasos...")
        
        if self.data is None:
            raise ValueError("Dados não carregados. Use load_data() primeiro.")
        
        # Análise por aeroporto
        airport_stats = self.data.groupby(airport_col).agg({
            delay_col: ['count', 'sum', 'mean'],
            'atraso_horas': ['mean', 'median', 'std'] if 'atraso_horas' in self.data.columns else 'mean'
        }).round(3)
        
        # Achatar colunas multi-nível
        airport_stats.columns = ['_'.join(col).strip() for col in airport_stats.columns.values]
        
        # Renomear colunas para melhor interpretação
        column_mapping = {
            f'{delay_col}_count': 'total_voos',
            f'{delay_col}_sum': 'voos_atrasados',
            f'{delay_col}_mean': 'perc_atrasos'
        }
        
        airport_stats = airport_stats.rename(columns=column_mapping)
        
        # Calcular percentual de atrasos
        airport_stats['perc_atrasos'] = (airport_stats['perc_atrasos'] * 100).round(2)
        
        # Filtrar aeroportos com pelo menos 100 voos para ter significância estatística
        airport_stats = airport_stats[airport_stats['total_voos'] >= 100]
        
        # Ordenar por número total de atrasos
        airport_stats = airport_stats.sort_values('voos_atrasados', ascending=False)
        
        # Adicionar ranking
        airport_stats['ranking_atrasos'] = range(1, len(airport_stats) + 1)
        
        self.analysis_results['airport_ranking'] = airport_stats
        
        logger.info(f"Ranking de aeroportos calculado: {len(airport_stats)} aeroportos analisados")
        
        return airport_stats
    
    def airport_delay_evolution(self, delay_col: str = 'tem_atraso',
                              airport_col: str = 'airport_origin',
                              time_col: str = 'ano') -> pd.DataFrame:
        """
        Analisa evolução dos atrasos por aeroporto ao longo do tempo
        
        Args:
            delay_col: Nome da coluna que indica atraso
            airport_col: Nome da coluna com código do aeroporto
            time_col: Nome da coluna temporal (ano, mês, etc.)
            
        Returns:
            DataFrame com evolução temporal dos atrasos
        """
        logger.info("Analisando evolução temporal dos atrasos por aeroporto...")
        
        # Análise temporal por aeroporto
        evolution = self.data.groupby([airport_col, time_col]).agg({
            delay_col: ['count', 'sum', 'mean']
        }).round(3)
        
        # Achatar colunas
        evolution.columns = ['_'.join(col).strip() for col in evolution.columns.values]
        evolution = evolution.rename(columns={
            f'{delay_col}_count': 'total_voos',
            f'{delay_col}_sum': 'voos_atrasados',
            f'{delay_col}_mean': 'perc_atrasos'
        })
        
        # Converter percentual
        evolution['perc_atrasos'] = (evolution['perc_atrasos'] * 100).round(2)
        
        # Reset index para facilitar manipulação
        evolution = evolution.reset_index()
        
        # Calcular taxa de crescimento ano a ano por aeroporto
        evolution_with_growth = []
        
        for airport in evolution[airport_col].unique():
            airport_data = evolution[evolution[airport_col] == airport].sort_values(time_col)
            
            if len(airport_data) > 1:
                # Calcular crescimento percentual
                airport_data['crescimento_voos_atrasados'] = airport_data['voos_atrasados'].pct_change() * 100
                airport_data['crescimento_perc_atrasos'] = airport_data['perc_atrasos'].diff()
                
            evolution_with_growth.append(airport_data)
        
        evolution_final = pd.concat(evolution_with_growth, ignore_index=True)
        
        self.analysis_results['airport_evolution'] = evolution_final
        
        logger.info("Evolução temporal calculada com sucesso")
        
        return evolution_final
    
    def general_delay_trend(self, delay_col: str = 'tem_atraso',
                          time_col: str = 'ano') -> Dict:
        """
        Analisa tendência geral dos atrasos
        
        Args:
            delay_col: Nome da coluna que indica atraso
            time_col: Nome da coluna temporal
            
        Returns:
            Dicionário com análise de tendência
        """
        logger.info("Analisando tendência geral dos atrasos...")
        
        # Análise temporal geral
        trend_data = self.data.groupby(time_col).agg({
            delay_col: ['count', 'sum', 'mean'],
            'atraso_horas': ['mean', 'median'] if 'atraso_horas' in self.data.columns else 'mean'
        }).round(3)
        
        # Achatar colunas
        trend_data.columns = ['_'.join(col).strip() for col in trend_data.columns.values]
        trend_data = trend_data.rename(columns={
            f'{delay_col}_count': 'total_voos',
            f'{delay_col}_sum': 'voos_atrasados',
            f'{delay_col}_mean': 'perc_atrasos'
        })
        
        trend_data['perc_atrasos'] = (trend_data['perc_atrasos'] * 100).round(2)
        
        # Calcular tendência usando regressão linear
        years = trend_data.index.values
        delays_pct = trend_data['perc_atrasos'].values
        
        # Regressão linear simples
        slope, intercept, r_value, p_value, std_err = stats.linregress(years, delays_pct)
        
        # Interpretação da tendência
        if slope > 0.5:
            trend_interpretation = "Crescente (atrasos aumentando)"
        elif slope < -0.5:
            trend_interpretation = "Decrescente (atrasos diminuindo)"
        else:
            trend_interpretation = "Estável (sem tendência clara)"
        
        trend_analysis = {
            'dados_temporais': trend_data,
            'slope': slope,
            'r_squared': r_value**2,
            'p_value': p_value,
            'interpretacao': trend_interpretation,
            'variacao_anual_media': slope,
            'significancia_estatistica': p_value < 0.05
        }
        
        self.analysis_results['general_trend'] = trend_analysis
        
        logger.info(f"Tendência geral: {trend_interpretation}")
        
        return trend_analysis
    
    def weekday_delay_analysis(self, delay_col: str = 'tem_atraso',
                             year_col: str = 'ano',
                             weekday_col: str = 'dia_semana') -> pd.DataFrame:
        """
        Analisa atrasos por dia da semana ao longo dos anos
        
        Args:
            delay_col: Nome da coluna que indica atraso
            year_col: Nome da coluna de ano
            weekday_col: Nome da coluna de dia da semana
            
        Returns:
            DataFrame com análise por dia da semana
        """
        logger.info("Analisando atrasos por dia da semana...")
        
        # Mapeamento de dias da semana
        weekday_names = {
            0: 'Segunda', 1: 'Terça', 2: 'Quarta', 3: 'Quinta',
            4: 'Sexta', 5: 'Sábado', 6: 'Domingo'
        }
        
        # Análise por dia da semana e ano
        weekday_analysis = self.data.groupby([year_col, weekday_col]).agg({
            delay_col: ['count', 'sum', 'mean']
        }).round(3)
        
        # Achatar colunas
        weekday_analysis.columns = ['_'.join(col).strip() for col in weekday_analysis.columns.values]
        weekday_analysis = weekday_analysis.rename(columns={
            f'{delay_col}_count': 'total_voos',
            f'{delay_col}_sum': 'voos_atrasados',
            f'{delay_col}_mean': 'perc_atrasos'
        })
        
        weekday_analysis['perc_atrasos'] = (weekday_analysis['perc_atrasos'] * 100).round(2)
        
        # Reset index
        weekday_analysis = weekday_analysis.reset_index()
        
        # Adicionar nome do dia da semana
        weekday_analysis['nome_dia'] = weekday_analysis[weekday_col].map(weekday_names)
        
        # Análise geral por dia da semana (todos os anos)
        weekday_summary = self.data.groupby(weekday_col).agg({
            delay_col: ['count', 'sum', 'mean']
        }).round(3)
        
        weekday_summary.columns = ['_'.join(col).strip() for col in weekday_summary.columns.values]
        weekday_summary = weekday_summary.rename(columns={
            f'{delay_col}_count': 'total_voos',
            f'{delay_col}_sum': 'voos_atrasados',
            f'{delay_col}_mean': 'perc_atrasos'
        })
        
        weekday_summary['perc_atrasos'] = (weekday_summary['perc_atrasos'] * 100).round(2)
        weekday_summary['nome_dia'] = weekday_summary.index.map(weekday_names)
        weekday_summary = weekday_summary.sort_values('perc_atrasos', ascending=False)
        
        self.analysis_results['weekday_analysis'] = {
            'por_ano': weekday_analysis,
            'resumo_geral': weekday_summary
        }
        
        logger.info("Análise por dia da semana concluída")
        
        return weekday_analysis
    
    def time_period_delay_analysis(self, delay_col: str = 'tem_atraso',
                                 year_col: str = 'ano',
                                 period_col: str = 'periodo_dia') -> pd.DataFrame:
        """
        Analisa atrasos por período do dia ao longo dos anos
        
        Args:
            delay_col: Nome da coluna que indica atraso
            year_col: Nome da coluna de ano
            period_col: Nome da coluna de período do dia
            
        Returns:
            DataFrame com análise por período do dia
        """
        logger.info("Analisando atrasos por período do dia...")
        
        # Análise por período do dia e ano
        period_analysis = self.data.groupby([year_col, period_col]).agg({
            delay_col: ['count', 'sum', 'mean']
        }).round(3)
        
        # Achatar colunas
        period_analysis.columns = ['_'.join(col).strip() for col in period_analysis.columns.values]
        period_analysis = period_analysis.rename(columns={
            f'{delay_col}_count': 'total_voos',
            f'{delay_col}_sum': 'voos_atrasados',
            f'{delay_col}_mean': 'perc_atrasos'
        })
        
        period_analysis['perc_atrasos'] = (period_analysis['perc_atrasos'] * 100).round(2)
        period_analysis = period_analysis.reset_index()
        
        # Análise geral por período (todos os anos)
        period_summary = self.data.groupby(period_col).agg({
            delay_col: ['count', 'sum', 'mean']
        }).round(3)
        
        period_summary.columns = ['_'.join(col).strip() for col in period_summary.columns.values]
        period_summary = period_summary.rename(columns={
            f'{delay_col}_count': 'total_voos',
            f'{delay_col}_sum': 'voos_atrasados',
            f'{delay_col}_mean': 'perc_atrasos'
        })
        
        period_summary['perc_atrasos'] = (period_summary['perc_atrasos'] * 100).round(2)
        period_summary = period_summary.sort_values('perc_atrasos', ascending=False)
        
        self.analysis_results['period_analysis'] = {
            'por_ano': period_analysis,
            'resumo_geral': period_summary
        }
        
        logger.info("Análise por período do dia concluída")
        
        return period_analysis
    
    def airline_delay_analysis(self, delay_col: str = 'tem_atraso',
                             year_col: str = 'ano',
                             airline_col: str = 'airline') -> pd.DataFrame:
        """
        Analisa companhias que mais atrasam por ano
        
        Args:
            delay_col: Nome da coluna que indica atraso
            year_col: Nome da coluna de ano
            airline_col: Nome da coluna da companhia aérea
            
        Returns:
            DataFrame com análise por companhia aérea
        """
        logger.info("Analisando atrasos por companhia aérea...")
        
        # Análise por companhia e ano
        airline_analysis = self.data.groupby([year_col, airline_col]).agg({
            delay_col: ['count', 'sum', 'mean'],
            'atraso_horas': ['mean', 'median'] if 'atraso_horas' in self.data.columns else 'mean'
        }).round(3)
        
        # Achatar colunas
        airline_analysis.columns = ['_'.join(col).strip() for col in airline_analysis.columns.values]
        airline_analysis = airline_analysis.rename(columns={
            f'{delay_col}_count': 'total_voos',
            f'{delay_col}_sum': 'voos_atrasados',
            f'{delay_col}_mean': 'perc_atrasos'
        })
        
        airline_analysis['perc_atrasos'] = (airline_analysis['perc_atrasos'] * 100).round(2)
        airline_analysis = airline_analysis.reset_index()
        
        # Filtrar companhias com pelo menos 500 voos por ano para significância
        airline_analysis = airline_analysis[airline_analysis['total_voos'] >= 500]
        
        # Ranking por ano
        airline_rankings = []
        for year in airline_analysis[year_col].unique():
            year_data = airline_analysis[airline_analysis[year_col] == year]
            year_data = year_data.sort_values('perc_atrasos', ascending=False)
            year_data['ranking_atrasos'] = range(1, len(year_data) + 1)
            airline_rankings.append(year_data)
        
        airline_analysis_final = pd.concat(airline_rankings, ignore_index=True)
        
        # Análise geral por companhia (todos os anos)
        airline_summary = self.data.groupby(airline_col).agg({
            delay_col: ['count', 'sum', 'mean'],
            'atraso_horas': ['mean', 'median'] if 'atraso_horas' in self.data.columns else 'mean'
        }).round(3)
        
        airline_summary.columns = ['_'.join(col).strip() for col in airline_summary.columns.values]
        airline_summary = airline_summary.rename(columns={
            f'{delay_col}_count': 'total_voos',
            f'{delay_col}_sum': 'voos_atrasados',
            f'{delay_col}_mean': 'perc_atrasos'
        })
        
        airline_summary['perc_atrasos'] = (airline_summary['perc_atrasos'] * 100).round(2)
        airline_summary = airline_summary[airline_summary['total_voos'] >= 1000]  # Mínimo para análise geral
        airline_summary = airline_summary.sort_values('perc_atrasos', ascending=False)
        airline_summary['ranking_geral'] = range(1, len(airline_summary) + 1)
        
        self.analysis_results['airline_analysis'] = {
            'por_ano': airline_analysis_final,
            'resumo_geral': airline_summary
        }
        
        logger.info("Análise por companhia aérea concluída")
        
        return airline_analysis_final
    
    def seasonal_analysis(self, delay_col: str = 'tem_atraso',
                        season_col: str = 'estacao') -> Dict:
        """
        Analisa sazonalidade dos atrasos
        
        Args:
            delay_col: Nome da coluna que indica atraso
            season_col: Nome da coluna de estação
            
        Returns:
            Dicionário com análise sazonal
        """
        logger.info("Analisando sazonalidade dos atrasos...")
        
        # Análise por estação
        seasonal_stats = self.data.groupby(season_col).agg({
            delay_col: ['count', 'sum', 'mean'],
            'atraso_horas': ['mean', 'std'] if 'atraso_horas' in self.data.columns else 'mean'
        }).round(3)
        
        seasonal_stats.columns = ['_'.join(col).strip() for col in seasonal_stats.columns.values]
        seasonal_stats = seasonal_stats.rename(columns={
            f'{delay_col}_count': 'total_voos',
            f'{delay_col}_sum': 'voos_atrasados',
            f'{delay_col}_mean': 'perc_atrasos'
        })
        
        seasonal_stats['perc_atrasos'] = (seasonal_stats['perc_atrasos'] * 100).round(2)
        
        # Teste estatístico para diferenças entre estações
        seasons = self.data[season_col].unique()
        if len(seasons) > 2:
            season_groups = [self.data[self.data[season_col] == season][delay_col] 
                           for season in seasons]
            
            try:
                # ANOVA para testar diferenças entre estações
                f_stat, p_value = stats.f_oneway(*season_groups)
                statistical_significance = p_value < 0.05
            except:
                f_stat, p_value = None, None
                statistical_significance = False
        else:
            f_stat, p_value = None, None
            statistical_significance = False
        
        seasonal_analysis = {
            'estatisticas': seasonal_stats,
            'f_statistic': f_stat,
            'p_value': p_value,
            'significancia_estatistica': statistical_significance
        }
        
        self.analysis_results['seasonal_analysis'] = seasonal_analysis
        
        logger.info("Análise sazonal concluída")
        
        return seasonal_analysis
    
    def comprehensive_analysis(self) -> Dict:
        """
        Executa todas as análises principais
        
        Returns:
            Dicionário com todos os resultados de análise
        """
        logger.info("Executando análise abrangente...")
        
        if self.data is None:
            raise ValueError("Dados não carregados. Use load_data() primeiro.")
        
        # Identificar colunas automaticamente
        delay_col = 'tem_atraso' if 'tem_atraso' in self.data.columns else None
        airport_col = None
        airline_col = None
        
        # Buscar colunas de aeroporto e companhia
        for col in self.data.columns:
            if any(word in col.lower() for word in ['airport', 'aeroporto', 'origin']):
                airport_col = col
                break
        
        for col in self.data.columns:
            if any(word in col.lower() for word in ['airline', 'companhia', 'carrier']):
                airline_col = col
                break
        
        # Executar todas as análises
        try:
            if delay_col and airport_col:
                self.airport_delay_ranking(delay_col, airport_col)
                self.airport_delay_evolution(delay_col, airport_col)
            
            if delay_col:
                self.general_delay_trend(delay_col)
                
                if 'dia_semana' in self.data.columns:
                    self.weekday_delay_analysis(delay_col)
                
                if 'periodo_dia' in self.data.columns:
                    self.time_period_delay_analysis(delay_col)
                
                if 'estacao' in self.data.columns:
                    self.seasonal_analysis(delay_col)
            
            if delay_col and airline_col:
                self.airline_delay_analysis(delay_col, airline_col=airline_col)
            
        except Exception as e:
            logger.error(f"Erro durante análise abrangente: {e}")
        
        logger.info("Análise abrangente concluída")
        
        return self.analysis_results
    
    def generate_summary_report(self) -> str:
        """
        Gera relatório resumo das análises
        
        Returns:
            String com relatório formatado
        """
        if not self.analysis_results:
            return "Nenhuma análise foi executada ainda."
        
        report = []
        report.append("# RELATÓRIO DE ANÁLISE DE ATRASOS EM VOOS")
        report.append("=" * 50)
        report.append(f"Data da análise: {datetime.now().strftime('%d/%m/%Y %H:%M')}")
        report.append(f"Total de registros analisados: {len(self.data) if self.data is not None else 'N/A'}")
        report.append("")
        
        # Tendência geral
        if 'general_trend' in self.analysis_results:
            trend = self.analysis_results['general_trend']
            report.append("## TENDÊNCIA GERAL DOS ATRASOS")
            report.append(f"- Interpretação: {trend['interpretacao']}")
            report.append(f"- Variação anual média: {trend['variacao_anual_media']:.2f}% ao ano")
            report.append(f"- R² (qualidade do ajuste): {trend['r_squared']:.3f}")
            report.append(f"- Significância estatística: {'Sim' if trend['significancia_estatistica'] else 'Não'}")
            report.append("")
        
        # Top aeroportos com atrasos
        if 'airport_ranking' in self.analysis_results:
            ranking = self.analysis_results['airport_ranking'].head(5)
            report.append("## TOP 5 AEROPORTOS COM MAIS ATRASOS")
            for idx, row in ranking.iterrows():
                report.append(f"- {idx}: {row['voos_atrasados']} atrasos ({row['perc_atrasos']:.1f}% dos voos)")
            report.append("")
        
        # Análise sazonal
        if 'seasonal_analysis' in self.analysis_results:
            seasonal = self.analysis_results['seasonal_analysis']['estatisticas']
            worst_season = seasonal.loc[seasonal['perc_atrasos'].idxmax()]
            report.append("## ANÁLISE SAZONAL")
            report.append(f"- Pior estação: {worst_season.name} ({worst_season['perc_atrasos']:.1f}% de atrasos)")
            report.append("")
        
        return "\n".join(report) 