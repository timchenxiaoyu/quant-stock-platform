'use client';

import React from 'react';
import { Row, Col, Card, Statistic, Table, Tag, Space, Typography } from 'antd';
import {
  ArrowUpOutlined,
  ArrowDownOutlined,
  SyncOutlined,
  CheckCircleOutlined,
} from '@ant-design/icons';
import { useQuery } from '@tanstack/react-query';
import ReactECharts from 'echarts-for-react';
import { dataApi, modelApi, tradingApi } from '@/services/api';

const { Title } = Typography;

export default function DashboardPage() {
  const { data: market } = useQuery({ queryKey: ['market-overview'], queryFn: dataApi.getMarketOverview });
  const { data: predictions } = useQuery({
    queryKey: ['latest-predictions'],
    queryFn: () => modelApi.getLatestPredictions({ top_n: 10 }),
  });
  const { data: accounts } = useQuery({ queryKey: ['trading-accounts'], queryFn: tradingApi.getAccounts });
  const { data: syncStatus } = useQuery({ queryKey: ['sync-status'], queryFn: dataApi.getSyncStatus });

  const overview = (market as any)?.data;
  const topStocks = (predictions as any)?.data?.items || [];
  const accountList = (accounts as any)?.data || [];
  const sync = (syncStatus as any)?.data;

  const predictionColumns = [
    { title: '排名', dataIndex: 'rank', key: 'rank', width: 60 },
    { title: '代码', dataIndex: 'ts_code', key: 'ts_code', width: 100 },
    { title: '名称', dataIndex: 'stock_name', key: 'stock_name', width: 80 },
    {
      title: '预测得分',
      dataIndex: 'score',
      key: 'score',
      width: 100,
      render: (v: number) => <span style={{ color: '#1677ff', fontWeight: 600 }}>{v?.toFixed(4)}</span>,
    },
    {
      title: '行业',
      dataIndex: 'industry',
      key: 'industry',
      width: 100,
      render: (v: string) => <Tag>{v || '-'}</Tag>,
    },
  ];

  const indexChartOption = {
    tooltip: { trigger: 'axis' as const },
    grid: { left: 50, right: 20, top: 20, bottom: 30 },
    xAxis: { type: 'category' as const, data: overview?.index_dates || [] },
    yAxis: { type: 'value' as const, scale: true },
    series: [
      {
        name: '沪深300',
        type: 'line',
        data: overview?.index_values || [],
        smooth: true,
        lineStyle: { width: 2 },
        areaStyle: { opacity: 0.1 },
      },
    ],
  };

  return (
    <div>
      <Title level={4} style={{ marginBottom: 24 }}>Dashboard</Title>

      <Row gutter={[16, 16]}>
        <Col xs={24} sm={12} md={6}>
          <Card>
            <Statistic
              title="上涨家数"
              value={overview?.up_count || 0}
              valueStyle={{ color: '#cf1322' }}
              prefix={<ArrowUpOutlined />}
            />
          </Card>
        </Col>
        <Col xs={24} sm={12} md={6}>
          <Card>
            <Statistic
              title="下跌家数"
              value={overview?.down_count || 0}
              valueStyle={{ color: '#3f8600' }}
              prefix={<ArrowDownOutlined />}
            />
          </Card>
        </Col>
        <Col xs={24} sm={12} md={6}>
          <Card>
            <Statistic title="平盘家数" value={overview?.flat_count || 0} />
          </Card>
        </Col>
        <Col xs={24} sm={12} md={6}>
          <Card>
            <Statistic
              title="数据状态"
              value={sync?.last_sync_date || '未同步'}
              prefix={sync?.is_syncing ? <SyncOutlined spin /> : <CheckCircleOutlined />}
              valueStyle={{ fontSize: 16 }}
            />
          </Card>
        </Col>
      </Row>

      <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
        <Col xs={24} lg={14}>
          <Card title="大盘走势（沪深300）">
            <ReactECharts option={indexChartOption} style={{ height: 300 }} />
          </Card>
        </Col>
        <Col xs={24} lg={10}>
          <Card title="模拟交易概况">
            {accountList.length > 0 ? (
              <Space direction="vertical" style={{ width: '100%' }}>
                {accountList.slice(0, 3).map((acc: any) => (
                  <Card key={acc.id} size="small" style={{ background: '#1a1a1a' }}>
                    <Row justify="space-between">
                      <Col>
                        <div style={{ fontWeight: 600 }}>{acc.name}</div>
                        <div style={{ color: '#888', fontSize: 12 }}>
                          初始资金: {(acc.initial_cash / 10000).toFixed(1)}万
                        </div>
                      </Col>
                      <Col>
                        <Statistic
                          value={acc.total_pnl_pct || 0}
                          precision={2}
                          suffix="%"
                          valueStyle={{
                            color: (acc.total_pnl_pct || 0) >= 0 ? '#cf1322' : '#3f8600',
                            fontSize: 16,
                          }}
                        />
                      </Col>
                    </Row>
                  </Card>
                ))}
              </Space>
            ) : (
              <div style={{ textAlign: 'center', padding: 40, color: '#666' }}>暂无模拟交易账户</div>
            )}
          </Card>
        </Col>
      </Row>

      <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
        <Col span={24}>
          <Card title="今日选股推荐 Top 10">
            <Table
              columns={predictionColumns}
              dataSource={topStocks}
              rowKey="ts_code"
              pagination={false}
              size="small"
            />
          </Card>
        </Col>
      </Row>
    </div>
  );
}
