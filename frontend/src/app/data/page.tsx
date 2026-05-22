'use client';

import React, { useState } from 'react';
import {
  App,
  Card,
  Row,
  Col,
  Table,
  Button,
  Input,
  Select,
  Space,
  Tag,
  Typography,
  Statistic,
  Spin,
  Segmented,
} from 'antd';
import {
  SyncOutlined,
  CloudSyncOutlined,
  SearchOutlined,
  CheckCircleOutlined,
  LoadingOutlined,
  DatabaseOutlined,
  CalendarOutlined,
  BarChartOutlined,
} from '@ant-design/icons';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import ReactECharts from 'echarts-for-react';
import dayjs from 'dayjs';
import { dataApi } from '@/services/api';

const { Title } = Typography;

const MARKET_OPTIONS = [
  { label: 'A 股', value: 'CN' },
  { label: '港股', value: 'HK' },
  { label: '美股', value: 'US' },
];

const CN_INDUSTRY_OPTIONS = [
  '银行', '房地产', '医药生物', '电子', '计算机', '食品饮料', '有色金属',
  '机械设备', '电力设备', '汽车', '化工', '传媒', '通信', '非银金融',
  '农林牧渔', '建筑装饰', '交通运输', '钢铁', '纺织服饰', '公用事业',
];

type StockRow = {
  ts_code: string;
  name?: string;
  industry?: string;
  list_date?: string;
  is_st?: boolean;
  close?: number;
  pct_chg?: number;
};

export default function DataPage() {
  const { message } = App.useApp();
  const queryClient = useQueryClient();
  const [market, setMarket] = useState<string>('CN');
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(20);
  const [search, setSearch] = useState('');
  const [industry, setIndustry] = useState<string | undefined>(undefined);
  const [expandedRowKeys, setExpandedRowKeys] = useState<string[]>([]);

  const { data: stocksData, isLoading } = useQuery({
    queryKey: ['stocks', market, page, pageSize, search, industry],
    queryFn: () =>
      dataApi.getStocks({
        page,
        page_size: pageSize,
        market,
        keyword: search || undefined,
        industry: industry || undefined,
      }),
  });

  const { data: syncStatus } = useQuery({
    queryKey: ['sync-status', market],
    queryFn: () => dataApi.getSyncStatus(market),
    refetchInterval: 5000,
  });

  const syncFullMutation = useMutation({
    mutationFn: dataApi.syncFull,
    onSuccess: () => {
      message.success('A 股全量同步任务已启动');
      queryClient.invalidateQueries({ queryKey: ['sync-status'] });
    },
    onError: () => message.error('全量同步启动失败'),
  });

  const syncIncrMutation = useMutation({
    mutationFn: dataApi.syncIncremental,
    onSuccess: () => {
      message.success('A 股增量同步任务已启动');
      queryClient.invalidateQueries({ queryKey: ['sync-status'] });
    },
    onError: () => message.error('增量同步启动失败'),
  });

  const syncHkFullMutation = useMutation({
    mutationFn: dataApi.syncHkFull,
    onSuccess: () => {
      message.success('港股全量同步任务已启动');
      queryClient.invalidateQueries({ queryKey: ['sync-status'] });
    },
    onError: () => message.error('港股全量同步启动失败'),
  });

  const syncHkIncrMutation = useMutation({
    mutationFn: dataApi.syncHkIncremental,
    onSuccess: () => {
      message.success('港股增量同步任务已启动');
      queryClient.invalidateQueries({ queryKey: ['sync-status'] });
    },
    onError: () => message.error('港股增量同步启动失败'),
  });

  const syncUsFullMutation = useMutation({
    mutationFn: dataApi.syncUsFull,
    onSuccess: () => {
      message.success('美股全量同步任务已启动');
      queryClient.invalidateQueries({ queryKey: ['sync-status'] });
    },
    onError: () => message.error('美股全量同步启动失败'),
  });

  const syncUsIncrMutation = useMutation({
    mutationFn: dataApi.syncUsIncremental,
    onSuccess: () => {
      message.success('美股增量同步任务已启动');
      queryClient.invalidateQueries({ queryKey: ['sync-status'] });
    },
    onError: () => message.error('美股增量同步启动失败'),
  });

  const convertQlibMutation = useMutation({
    mutationFn: () => dataApi.convertQlib(market),
    onSuccess: () => {
      message.success(`${market} Qlib 格式转换任务已启动`);
    },
    onError: () => message.error('Qlib 格式转换启动失败'),
  });

  const syncFinancialMutation = useMutation({
    mutationFn: dataApi.syncFinancialIndicators,
    onSuccess: () => {
      message.success('财务指标同步任务已启动（约需数十分钟）');
      queryClient.invalidateQueries({ queryKey: ['sync-status'] });
    },
    onError: () => message.error('财务指标同步启动失败'),
  });

  const syncIndexWeightsMutation = useMutation({
    mutationFn: dataApi.syncIndexWeights,
    onSuccess: () => {
      message.success('指数成分股同步任务已启动（约需数分钟）');
      queryClient.invalidateQueries({ queryKey: ['sync-status'] });
    },
    onError: () => message.error('指数成分股同步启动失败'),
  });

  const stocks: StockRow[] = (stocksData as any)?.data?.items || (stocksData as any)?.items || [];
  const total = (stocksData as any)?.data?.total || (stocksData as any)?.total || 0;
  const sync = (syncStatus as any)?.data || syncStatus;

  const isSyncing = sync?.is_syncing
    || syncFullMutation.isPending || syncIncrMutation.isPending
    || syncHkFullMutation.isPending || syncHkIncrMutation.isPending
    || syncUsFullMutation.isPending || syncUsIncrMutation.isPending;
  const isDataWriting = isSyncing || convertQlibMutation.isPending;

  const handleMarketChange = (val: string | number) => {
    setMarket(val as string);
    setPage(1);
    setSearch('');
    setIndustry(undefined);
    setExpandedRowKeys([]);
  };

  const renderSyncButtons = () => {
    if (market === 'CN') {
      return (
        <Space>
          <Button
            type="primary"
            icon={<CloudSyncOutlined />}
            loading={syncFullMutation.isPending}
            onClick={() => syncFullMutation.mutate()}
            disabled={isDataWriting}
          >
            全量同步
          </Button>
          <Button
            icon={<SyncOutlined />}
            loading={syncIncrMutation.isPending}
            onClick={() => syncIncrMutation.mutate()}
            disabled={isDataWriting}
          >
            增量同步
          </Button>
          <Button
            icon={<DatabaseOutlined />}
            loading={convertQlibMutation.isPending}
            onClick={() => convertQlibMutation.mutate()}
            disabled={isDataWriting}
          >
            转换 Qlib
          </Button>
          <Button
            icon={<BarChartOutlined />}
            loading={syncFinancialMutation.isPending}
            onClick={() => syncFinancialMutation.mutate()}
            disabled={isDataWriting || syncFinancialMutation.isPending}
          >
            同步财务指标
          </Button>
          <Button
            icon={<DatabaseOutlined />}
            loading={syncIndexWeightsMutation.isPending}
            onClick={() => syncIndexWeightsMutation.mutate()}
            disabled={isDataWriting || syncIndexWeightsMutation.isPending}
          >
            同步成分股
          </Button>
        </Space>
      );
    }
    if (market === 'HK') {
      return (
        <Space>
          <Button
            type="primary"
            icon={<CloudSyncOutlined />}
            loading={syncHkFullMutation.isPending}
            onClick={() => syncHkFullMutation.mutate()}
            disabled={isDataWriting}
          >
            全量同步
          </Button>
          <Button
            icon={<SyncOutlined />}
            loading={syncHkIncrMutation.isPending}
            onClick={() => syncHkIncrMutation.mutate()}
            disabled={isDataWriting}
          >
            增量同步
          </Button>
          <Button
            icon={<DatabaseOutlined />}
            loading={convertQlibMutation.isPending}
            onClick={() => convertQlibMutation.mutate()}
            disabled={isDataWriting}
          >
            转换 Qlib
          </Button>
        </Space>
      );
    }
    return (
      <Space>
        <Button
          type="primary"
          icon={<CloudSyncOutlined />}
          loading={syncUsFullMutation.isPending}
          onClick={() => syncUsFullMutation.mutate()}
          disabled={isDataWriting}
        >
          全量同步
        </Button>
        <Button
          icon={<SyncOutlined />}
          loading={syncUsIncrMutation.isPending}
          onClick={() => syncUsIncrMutation.mutate()}
          disabled={isDataWriting}
        >
          增量同步
        </Button>
        <Button
          icon={<DatabaseOutlined />}
          loading={convertQlibMutation.isPending}
          onClick={() => convertQlibMutation.mutate()}
          disabled={isDataWriting}
        >
          转换 Qlib
        </Button>
      </Space>
    );
  };

  const columns = [
    {
      title: '代码',
      dataIndex: 'ts_code',
      key: 'ts_code',
      width: 110,
      render: (v: string) => <span style={{ fontWeight: 600 }}>{v}</span>,
    },
    { title: '名称', dataIndex: 'name', key: 'name', width: 120 },
    ...(market === 'CN' ? [
      {
        title: '行业',
        dataIndex: 'industry',
        key: 'industry',
        width: 100,
        render: (v: string) => <Tag color="blue">{v || '-'}</Tag>,
      },
    ] : []),
    {
      title: '上市日期',
      dataIndex: 'list_date',
      key: 'list_date',
      width: 120,
      render: (v: string) => v ? dayjs(v).format('YYYY-MM-DD') : '-',
    },
    ...(market === 'CN' ? [
      {
        title: 'ST',
        dataIndex: 'is_st',
        key: 'is_st',
        width: 60,
        render: (v: boolean) =>
          v ? <Tag color="red">ST</Tag> : <Tag color="green">正常</Tag>,
      },
    ] : []),
    {
      title: '最新价',
      dataIndex: 'close',
      key: 'close',
      width: 100,
      render: (v: number) => v?.toFixed(2) ?? '-',
    },
    {
      title: '涨跌幅',
      dataIndex: 'pct_chg',
      key: 'pct_chg',
      width: 100,
      render: (v: number) => {
        if (v == null) return '-';
        const color = v > 0 ? '#cf1322' : v < 0 ? '#3f8600' : '#d9d9d9';
        return <span style={{ color, fontWeight: 600 }}>{v > 0 ? '+' : ''}{v.toFixed(2)}%</span>;
      },
    },
  ];

  return (
    <div>
      <Row align="middle" justify="space-between" style={{ marginBottom: 24 }}>
        <Col>
          <Title level={4} style={{ margin: 0 }}>数据管理</Title>
        </Col>
        <Col>
          <Segmented
            options={MARKET_OPTIONS}
            value={market}
            onChange={handleMarketChange}
            size="large"
          />
        </Col>
      </Row>

      <Row gutter={[16, 16]}>
        <Col span={24}>
          <Card>
            <Row justify="space-between" align="middle">
              <Col>{renderSyncButtons()}</Col>
              <Col>
                <Space split={<span style={{ color: '#555' }}>|</span>}>
                  <span>
                    状态：
                    {isSyncing ? (
                      <Tag icon={<LoadingOutlined />} color="processing">同步中</Tag>
                    ) : (
                      <Tag icon={<CheckCircleOutlined />} color="success">空闲</Tag>
                    )}
                  </span>
                  {sync?.running_task && (
                    <span>
                      任务：{sync.running_task.task_type} / {sync.running_task.market}
                    </span>
                  )}
                  <span>上次同步：{sync?.last_sync_date || '未同步'}</span>
                  <span>股票总数：{sync?.stock_count ?? 0}</span>
                </Space>
              </Col>
            </Row>
          </Card>
        </Col>
      </Row>

      {sync?.yearly_stats?.length > 0 && (
        <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
          <Col xs={24} lg={8}>
            <Card>
              <Row gutter={[16, 24]}>
                <Col span={12}>
                  <Statistic
                    title="数据起始日期"
                    value={sync.data_start_date || '-'}
                    prefix={<CalendarOutlined />}
                    valueStyle={{ fontSize: 18 }}
                  />
                </Col>
                <Col span={12}>
                  <Statistic
                    title="数据截止日期"
                    value={sync.last_sync_date || '-'}
                    prefix={<CalendarOutlined />}
                    valueStyle={{ fontSize: 18 }}
                  />
                </Col>
                <Col span={12}>
                  <Statistic
                    title="总记录数"
                    value={sync.total_records}
                    prefix={<BarChartOutlined />}
                    valueStyle={{ fontSize: 18 }}
                  />
                </Col>
                <Col span={12}>
                  <Statistic
                    title="股票总数"
                    value={sync.stock_count}
                    prefix={<DatabaseOutlined />}
                    valueStyle={{ fontSize: 18 }}
                  />
                </Col>
                {market === 'CN' && (
                  <Col span={12}>
                    <Statistic
                      title="财务指标条数"
                      value={sync.financial_indicator_count ?? 0}
                      prefix={<BarChartOutlined />}
                      valueStyle={{ fontSize: 18, color: sync.financial_indicator_count > 0 ? '#52c41a' : '#d9d9d9' }}
                    />
                  </Col>
                )}
                {market === 'CN' && (
                  <Col span={12}>
                    <Statistic
                      title="成分股缓存条数"
                      value={sync.index_weight_count ?? 0}
                      prefix={<DatabaseOutlined />}
                      valueStyle={{ fontSize: 18, color: sync.index_weight_count > 0 ? '#52c41a' : '#d9d9d9' }}
                    />
                  </Col>
                )}
              </Row>
            </Card>
          </Col>
          <Col xs={24} lg={16}>
            <Card title={`${MARKET_OPTIONS.find(m => m.value === market)?.label} 年度数据分布`} size="small">
              <ReactECharts
                option={{
                  tooltip: {
                    trigger: 'axis' as const,
                    axisPointer: { type: 'shadow' as const },
                  },
                  legend: { data: ['记录数', '股票数'] },
                  grid: { left: 60, right: 60, top: 40, bottom: 30 },
                  xAxis: {
                    type: 'category' as const,
                    data: sync.yearly_stats.map((s: any) => String(s.year)),
                  },
                  yAxis: [
                    {
                      type: 'value' as const,
                      name: '记录数',
                      axisLabel: {
                        formatter: (v: number) => v >= 10000 ? `${(v / 10000).toFixed(0)}万` : String(v),
                      },
                    },
                    {
                      type: 'value' as const,
                      name: '股票数',
                      splitLine: { show: false },
                    },
                  ],
                  series: [
                    {
                      name: '记录数',
                      type: 'bar',
                      data: sync.yearly_stats.map((s: any) => s.records),
                      itemStyle: { color: '#1677ff', borderRadius: [4, 4, 0, 0] },
                    },
                    {
                      name: '股票数',
                      type: 'line',
                      yAxisIndex: 1,
                      data: sync.yearly_stats.map((s: any) => s.stocks),
                      smooth: true,
                      lineStyle: { width: 2 },
                      itemStyle: { color: '#52c41a' },
                    },
                  ],
                }}
                style={{ height: 200 }}
              />
            </Card>
          </Col>
        </Row>
      )}

      <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
        <Col span={24}>
          <Card
            title="股票列表"
            extra={
              <Space>
                <Input
                  placeholder="搜索代码/名称"
                  prefix={<SearchOutlined />}
                  allowClear
                  style={{ width: 200 }}
                  value={search}
                  onChange={(e) => {
                    setSearch(e.target.value);
                    setPage(1);
                  }}
                />
                {market === 'CN' && (
                  <Select
                    placeholder="行业过滤"
                    allowClear
                    style={{ width: 140 }}
                    value={industry}
                    onChange={(v) => {
                      setIndustry(v);
                      setPage(1);
                    }}
                    options={CN_INDUSTRY_OPTIONS.map((i) => ({ label: i, value: i }))}
                  />
                )}
              </Space>
            }
          >
            <Table
              columns={columns as any}
              dataSource={stocks}
              rowKey="ts_code"
              loading={isLoading}
              size="middle"
              pagination={{
                current: page,
                pageSize,
                total,
                showSizeChanger: true,
                showTotal: (t) => `共 ${t} 条`,
                onChange: (p, ps) => {
                  setPage(p);
                  setPageSize(ps);
                },
              }}
              expandable={{
                expandedRowKeys,
                onExpand: (expanded, record) => {
                  setExpandedRowKeys(expanded ? [record.ts_code] : []);
                },
                expandedRowRender: (record) => <DailyDetail tsCode={record.ts_code} />,
              }}
            />
          </Card>
        </Col>
      </Row>
    </div>
  );
}

function DailyDetail({ tsCode }: { tsCode: string }) {
  const { data, isLoading } = useQuery({
    queryKey: ['stock-daily', tsCode],
    queryFn: () => dataApi.getStockDaily(tsCode, { limit: 60 }),
  });

  const dailyList: any[] = ((data as any)?.data || []).slice().reverse();

  if (isLoading) {
    return (
      <div style={{ textAlign: 'center', padding: 40 }}>
        <Spin />
      </div>
    );
  }

  const chartOption = {
    tooltip: {
      trigger: 'axis' as const,
      axisPointer: { type: 'cross' as const },
    },
    grid: { left: 60, right: 60, top: 30, bottom: 30 },
    xAxis: {
      type: 'category' as const,
      data: dailyList.map((d: any) => d.trade_date),
    },
    yAxis: [
      { type: 'value' as const, name: '价格', scale: true },
      { type: 'value' as const, name: '成交量', scale: true, splitLine: { show: false } },
    ],
    series: [
      {
        name: '收盘价',
        type: 'line',
        data: dailyList.map((d: any) => d.close),
        smooth: true,
        lineStyle: { width: 2 },
        itemStyle: { color: '#1677ff' },
      },
      {
        name: '成交量',
        type: 'bar',
        yAxisIndex: 1,
        data: dailyList.map((d: any) => d.volume),
        itemStyle: { color: 'rgba(22,119,255,0.2)' },
      },
    ],
  };

  const dailyColumns = [
    { title: '日期', dataIndex: 'trade_date', key: 'trade_date', width: 110 },
    { title: '开盘', dataIndex: 'open', key: 'open', width: 80, render: (v: number) => v?.toFixed(2) },
    { title: '最高', dataIndex: 'high', key: 'high', width: 80, render: (v: number) => v?.toFixed(2) },
    { title: '最低', dataIndex: 'low', key: 'low', width: 80, render: (v: number) => v?.toFixed(2) },
    { title: '收盘', dataIndex: 'close', key: 'close', width: 80, render: (v: number) => v?.toFixed(2) },
    {
      title: '涨跌幅',
      dataIndex: 'pct_chg',
      key: 'pct_chg',
      width: 90,
      render: (v: number) => {
        if (v == null) return '-';
        const color = v > 0 ? '#cf1322' : v < 0 ? '#3f8600' : '#d9d9d9';
        return <span style={{ color }}>{v > 0 ? '+' : ''}{v.toFixed(2)}%</span>;
      },
    },
    {
      title: '成交量',
      dataIndex: 'volume',
      key: 'volume',
      width: 110,
      render: (v: number) => v?.toLocaleString() ?? '-',
    },
    {
      title: '成交额',
      dataIndex: 'amount',
      key: 'amount',
      width: 120,
      render: (v: number) => v ? (v / 10).toFixed(2) : '-',
    },
  ];

  return (
    <div style={{ padding: '8px 0' }}>
      <Row gutter={[16, 16]}>
        <Col span={24}>
          <Card size="small" title={`${tsCode} 近60个交易日走势`}>
            <ReactECharts option={chartOption} style={{ height: 260 }} />
          </Card>
        </Col>
        <Col span={24}>
          <Table
            columns={dailyColumns}
            dataSource={dailyList.slice().reverse().slice(0, 20)}
            rowKey="trade_date"
            size="small"
            pagination={false}
            scroll={{ y: 300 }}
          />
        </Col>
      </Row>
    </div>
  );
}
