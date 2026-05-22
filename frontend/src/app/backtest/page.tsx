'use client';

import React, { useState, useEffect, useMemo } from 'react';
import {
  Card,
  Row,
  Col,
  Table,
  Tag,
  Button,
  Modal,
  Form,
  Input,
  Select,
  InputNumber,
  DatePicker,
  Space,
  Statistic,
  Popconfirm,
  App,
  Typography,
  Spin,
  Progress,
  Alert,
  Descriptions,
  Steps,
  Timeline,
  Switch,
} from 'antd';
import {
  PlusOutlined,
  EyeOutlined,
  DeleteOutlined,
  ArrowUpOutlined,
  ArrowDownOutlined,
  ReloadOutlined,
  LoadingOutlined,
  CheckCircleOutlined,
  CloseCircleOutlined,
  ClockCircleOutlined,
  SyncOutlined,
} from '@ant-design/icons';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import ReactECharts from 'echarts-for-react';
import dayjs from 'dayjs';
import { backtestApi, modelApi, dataApi } from '@/services/api';

const { Title, Text } = Typography;
const { RangePicker } = DatePicker;

const BENCHMARK_LABEL: Record<string, string> = {
  hs300: '沪深300',
  csi300: '沪深300',
  zz500: '中证500',
  csi500: '中证500',
  zz1000: '中证1000',
  csi1000: '中证1000',
  SH000300: '沪深300',
  SH000905: '中证500',
  SH000852: '中证1000',
};

export default function BacktestPage() {
  const { message } = App.useApp();
  const queryClient = useQueryClient();
  const [createOpen, setCreateOpen] = useState(false);
  const [detailId, setDetailId] = useState<number | null>(null);
  const [form] = Form.useForm();
  const [mounted, setMounted] = useState(false);
  useEffect(() => { setMounted(true); }, []);

  const { data: syncStatusData } = useQuery({
    queryKey: ['sync-status'],
    queryFn: () => dataApi.getSyncStatus(),
  });
  const lastSyncDate = (syncStatusData as any)?.data?.last_sync_date;

  useEffect(() => {
    if (lastSyncDate) {
      const endDate = dayjs(lastSyncDate);
      const startDate = endDate.subtract(3, 'month');
      form.setFieldsValue({ dateRange: [startDate, endDate] });
    }
  }, [lastSyncDate, form]);

  const { data: tasksData, isLoading: tasksLoading } = useQuery({
    queryKey: ['backtest-tasks'],
    queryFn: () => backtestApi.getTasks(),
  });

  const { data: modelsData } = useQuery({
    queryKey: ['models-list'],
    queryFn: () => modelApi.getModels(),
  });

  const tasks = (tasksData as any)?.data?.items || (tasksData as any)?.data || [];
  const models = (modelsData as any)?.data?.items || (modelsData as any)?.data || [];

  const hasActiveTasks = useMemo(
    () => tasks.some((t: any) => t.status === 'pending' || t.status === 'running'),
    [tasks],
  );

  useEffect(() => {
    if (!hasActiveTasks) return;
    const timer = setInterval(() => {
      queryClient.invalidateQueries({ queryKey: ['backtest-tasks'] });
    }, 5000);
    return () => clearInterval(timer);
  }, [hasActiveTasks, queryClient]);

  const { data: detailData, isLoading: detailLoading } = useQuery({
    queryKey: ['backtest-detail', detailId],
    queryFn: () => backtestApi.getTaskDetail(detailId!),
    enabled: !!detailId,
  });

  const detail = (detailData as any)?.data;

  const detailIsActive = detail && (detail.status === 'pending' || detail.status === 'running');

  useEffect(() => {
    if (!detailId || !detailIsActive) return;
    const timer = setInterval(() => {
      queryClient.invalidateQueries({ queryKey: ['backtest-detail', detailId] });
      queryClient.invalidateQueries({ queryKey: ['backtest-progress', detailId] });
    }, 3000);
    return () => clearInterval(timer);
  }, [detailId, detailIsActive, queryClient]);

  const { data: progressData } = useQuery({
    queryKey: ['backtest-progress', detailId],
    queryFn: () => backtestApi.getTaskProgress(detailId!),
    enabled: !!detailId && detailIsActive,
    refetchInterval: detailIsActive ? 3000 : false,
  });

  const { data: navData } = useQuery({
    queryKey: ['backtest-nav', detailId],
    queryFn: () => backtestApi.getTaskNav(detailId!),
    enabled: !!detailId && detail?.status === 'completed',
  });

  const { data: tradesData } = useQuery({
    queryKey: ['backtest-trades', detailId],
    queryFn: () => backtestApi.getTaskTrades(detailId!, { page_size: 2000 }),
    enabled: !!detailId && detail?.status === 'completed',
  });

  const rawNav = (navData as any)?.data?.nav_data || {};
  const rawBenchNav = (navData as any)?.data?.benchmark_nav_data || {};
  const navList = Object.entries(rawNav).map(([date, nav]) => ({
    date,
    nav: nav as number,
    benchmark_nav: (rawBenchNav as any)[date] as number | undefined,
  }));
  const trades = (tradesData as any)?.data?.items || [];
  const [tradeSearch, setTradeSearch] = useState('');
  const progress = (progressData as any)?.data;
  const groupNavData = (navData as any)?.data?.group_nav_data || {};

  useEffect(() => {
    if (detail?.status === 'completed') {
      queryClient.invalidateQueries({ queryKey: ['backtest-nav', detailId] });
      queryClient.invalidateQueries({ queryKey: ['backtest-trades', detailId] });
    }
  }, [detail?.status, detailId, queryClient]);

  const runMutation = useMutation({
    mutationFn: (values: any) => backtestApi.runBacktest(values),
    onSuccess: () => {
      message.success('回测任务已提交');
      setCreateOpen(false);
      form.resetFields();
      queryClient.invalidateQueries({ queryKey: ['backtest-tasks'] });
    },
    onError: () => message.error('提交回测失败'),
  });

  const deleteMutation = useMutation({
    mutationFn: (id: number) => backtestApi.deleteTask(id),
    onSuccess: () => {
      message.success('已删除');
      queryClient.invalidateQueries({ queryKey: ['backtest-tasks'] });
      if (detailId) setDetailId(null);
    },
  });

  const handleCreate = (values: any) => {
    const [startDate, endDate] = values.dateRange || [];
    runMutation.mutate({
      name: values.name,
      model_id: values.model_id,
      strategy_type: values.strategy_type,
      start_date: startDate?.format('YYYY-MM-DD'),
      end_date: endDate?.format('YYYY-MM-DD'),
      topk: values.top_k,
      commission_rate: values.commission_rate,
      slippage: values.slippage,
      stamp_duty: values.stamp_duty,
      benchmark: values.benchmark,
      n_groups: values.n_groups,
      regenerate_predictions: values.regenerate_predictions || false,
    });
  };

  const statusMap: Record<string, { color: string; text: string; icon: React.ReactNode }> = {
    pending: { color: 'default', text: '等待中', icon: <ClockCircleOutlined /> },
    running: { color: 'processing', text: '运行中', icon: <SyncOutlined spin /> },
    completed: { color: 'success', text: '已完成', icon: <CheckCircleOutlined /> },
    failed: { color: 'error', text: '失败', icon: <CloseCircleOutlined /> },
  };

  const columns = [
    { title: '任务名', dataIndex: 'name', key: 'name', ellipsis: true },
    {
      title: '模型',
      dataIndex: 'model_name',
      key: 'model_name',
      width: 220,
      render: (v: string) => v || '-',
    },
    {
      title: '策略类型',
      dataIndex: 'strategy_type',
      key: 'strategy_type',
      width: 120,
      render: (v: string) => (v === 'industry_neutral' ? '行业中性' : 'TopK'),
    },
    {
      title: '基准',
      dataIndex: 'benchmark',
      key: 'benchmark',
      width: 100,
      render: (v: string) => BENCHMARK_LABEL[v] || v || '-',
    },
    {
      title: '时间范围',
      key: 'date_range',
      width: 200,
      render: (_: any, r: any) =>
        r.start_date && r.end_date ? `${r.start_date} ~ ${r.end_date}` : '-',
    },
    {
      title: '状态',
      dataIndex: 'status',
      key: 'status',
      width: 100,
      render: (v: string) => {
        const s = statusMap[v] || { color: 'default', text: v, icon: null };
        return <Tag icon={s.icon} color={s.color}>{s.text}</Tag>;
      },
    },
    {
      title: '操作',
      key: 'actions',
      width: 140,
      render: (_: any, record: any) => (
        <Space>
          <Button
            type="link"
            size="small"
            icon={<EyeOutlined />}
            onClick={() => setDetailId(record.id)}
          >
            查看
          </Button>
          <Popconfirm title="确认删除？" onConfirm={() => deleteMutation.mutate(record.id)}>
            <Button type="link" size="small" danger icon={<DeleteOutlined />}>
              删除
            </Button>
          </Popconfirm>
        </Space>
      ),
    },
  ];

  const metrics = detail?.metrics || detail?.result || {};

  const navChartOption = {
    tooltip: {
      trigger: 'axis' as const,
      axisPointer: { type: 'cross' as const },
    },
    legend: { data: ['策略净值', '基准净值'], textStyle: { color: '#ccc' } },
    grid: { left: 60, right: 30, top: 40, bottom: 30 },
    xAxis: {
      type: 'category' as const,
      data: navList.map((n: any) => n.date || n.trade_date),
      axisLabel: { color: '#999' },
    },
    yAxis: {
      type: 'value' as const,
      scale: true,
      axisLabel: { color: '#999' },
      splitLine: { lineStyle: { color: '#303030' } },
    },
    series: [
      {
        name: '策略净值',
        type: 'line',
        data: navList.map((n: any) => n.nav || n.strategy_nav),
        smooth: true,
        showSymbol: false,
        lineStyle: { width: 2, color: '#1677ff' },
        areaStyle: { opacity: 0.05, color: '#1677ff' },
      },
      {
        name: '基准净值',
        type: 'line',
        data: navList.map((n: any) => n.benchmark_nav),
        smooth: true,
        showSymbol: false,
        lineStyle: { width: 2, color: '#faad14' },
      },
    ],
  };

  const buildHeatmapOption = () => {
    if (!navList.length) return {};
    const monthlyReturns: Record<string, Record<string, number>> = {};
    navList.forEach((n: any, i: number) => {
      if (i === 0) return;
      const date = n.date || n.trade_date;
      if (!date) return;
      const y = date.slice(0, 4);
      const m = date.slice(5, 7);
      const key = `${y}-${m}`;
      const prev = navList[i - 1];
      const prevNav = prev.nav || (prev as any).strategy_nav || 1;
      const curNav = n.nav || (n as any).strategy_nav || 1;
      if (!monthlyReturns[key]) monthlyReturns[key] = { year: +y, month: +m, ret: 0 };
      monthlyReturns[key].ret = curNav / prevNav - 1;
    });

    const grouped: Record<string, number[]> = {};
    Object.values(monthlyReturns).forEach((item: any) => {
      if (!grouped[item.year]) grouped[item.year] = new Array(12).fill(null);
      grouped[item.year][item.month - 1] = item.ret;
    });

    const years = Object.keys(grouped).sort();
    const months = ['1月', '2月', '3月', '4月', '5月', '6月', '7月', '8月', '9月', '10月', '11月', '12月'];
    const data: [number, number, number | null][] = [];
    years.forEach((y, yi) => {
      for (let m = 0; m < 12; m++) {
        const val = grouped[y]?.[m];
        data.push([m, yi, val != null ? +(val * 100).toFixed(2) : null]);
      }
    });

    return {
      tooltip: {
        formatter: (p: any) => {
          if (p.value[2] == null) return '';
          return `${years[p.value[1]]}年${months[p.value[0]]}<br/>收益率: ${p.value[2]}%`;
        },
      },
      grid: { left: 60, right: 80, top: 10, bottom: 30 },
      xAxis: {
        type: 'category' as const,
        data: months,
        splitArea: { show: true },
        axisLabel: { color: '#999' },
      },
      yAxis: {
        type: 'category' as const,
        data: years,
        axisLabel: { color: '#999' },
      },
      visualMap: {
        min: -10,
        max: 10,
        calculable: true,
        orient: 'vertical' as const,
        right: 0,
        top: 'center',
        inRange: { color: ['#3f8600', '#1a1a2e', '#cf1322'] },
        textStyle: { color: '#999' },
      },
      series: [
        {
          type: 'heatmap',
          data: data.filter((d) => d[2] != null),
          label: {
            show: true,
            formatter: (p: any) => (p.value[2] != null ? `${p.value[2]}%` : ''),
            fontSize: 10,
            color: '#fff',
          },
          emphasis: { itemStyle: { shadowBlur: 10, shadowColor: 'rgba(0,0,0,0.5)' } },
        },
      ],
    };
  };

  const tradeColumns = [
    { title: '日期', dataIndex: 'trade_date', key: 'trade_date', width: 110 },
    { title: '代码', dataIndex: 'ts_code', key: 'ts_code', width: 100 },
    { title: '名称', dataIndex: 'stock_name', key: 'stock_name', width: 80 },
    {
      title: '方向',
      dataIndex: 'direction',
      key: 'direction',
      width: 60,
      render: (v: string) => (
        <Tag color={v === 'buy' ? 'red' : 'green'}>{v === 'buy' ? '买入' : '卖出'}</Tag>
      ),
    },
    { title: '数量', dataIndex: 'volume', key: 'volume', width: 80 },
    {
      title: '价格',
      dataIndex: 'price',
      key: 'price',
      width: 80,
      render: (v: number) => v?.toFixed(2),
    },
    {
      title: '金额',
      dataIndex: 'amount',
      key: 'amount',
      width: 120,
      render: (v: number) => v?.toLocaleString('zh-CN', { minimumFractionDigits: 2 }),
    },
  ];

  const renderTaskConfig = () => {
    if (!detail) return null;
    return (
      <Card title="任务配置" style={{ marginTop: 16 }}>
        <Descriptions column={{ xs: 1, sm: 2, md: 3 }} size="small">
          <Descriptions.Item label="策略类型">
            {detail.strategy_type === 'industry_neutral' ? '行业中性' : 'TopK'}
          </Descriptions.Item>
          <Descriptions.Item label="基准">
            {BENCHMARK_LABEL[detail.benchmark] || detail.benchmark}
          </Descriptions.Item>
          <Descriptions.Item label="时间范围">
            {detail.start_date} ~ {detail.end_date}
          </Descriptions.Item>
          <Descriptions.Item label="TopK">{detail.topk}</Descriptions.Item>
          <Descriptions.Item label="手续费率">{detail.commission_rate}</Descriptions.Item>
        </Descriptions>
      </Card>
    );
  };

  const renderProgress = () => {
    if (!detail || detail.status === 'completed') return null;

    if (detail.status === 'failed') {
      return (
        <Alert
          type="error"
          showIcon
          message="回测执行失败"
          description={detail.error_message || '未知错误'}
          style={{ marginTop: 16 }}
        />
      );
    }

    if (detail.status === 'pending' || detail.status === 'running') {
      const step = progress?.step || (detail.status === 'pending' ? '排队等待中' : '运行中');
      const pct = progress?.progress ?? (detail.status === 'pending' ? 0 : undefined);
      const progressDetail = progress?.detail;

      return (
        <Card title="执行进度" style={{ marginTop: 16 }}>
          <Space direction="vertical" style={{ width: '100%' }} size="middle">
            <Row align="middle" gutter={16}>
              <Col flex="auto">
                <Progress
                  percent={pct ?? 0}
                  status={detail.status === 'running' ? 'active' : 'normal'}
                  strokeColor={{ from: '#1677ff', to: '#52c41a' }}
                />
              </Col>
            </Row>
            <Space>
              <SyncOutlined spin style={{ color: '#1677ff' }} />
              <Text strong>{step}</Text>
              {progressDetail && <Text type="secondary">- {progressDetail}</Text>}
            </Space>
          </Space>
        </Card>
      );
    }

    return null;
  };

  return (
    <div>
      <Row justify="space-between" align="middle" style={{ marginBottom: 20 }}>
        <Col>
          <Space>
            <Title level={4} style={{ margin: 0 }}>策略回测</Title>
            {hasActiveTasks && (
              <Tag icon={<SyncOutlined spin />} color="processing">
                自动刷新中
              </Tag>
            )}
          </Space>
        </Col>
        <Col>
          <Space>
            <Button
              icon={<ReloadOutlined />}
              onClick={() => queryClient.invalidateQueries({ queryKey: ['backtest-tasks'] })}
            >
              刷新
            </Button>
            <Button type="primary" icon={<PlusOutlined />} onClick={() => setCreateOpen(true)}>
              新建回测
            </Button>
          </Space>
        </Col>
      </Row>

      <Card>
        <Table
          columns={columns}
          dataSource={tasks}
          rowKey="id"
          loading={tasksLoading}
          pagination={{ pageSize: 10, showSizeChanger: true }}
          size="middle"
          onRow={(record: any) => ({
            style: { cursor: 'pointer', background: detailId === record.id ? 'rgba(22,119,255,0.06)' : undefined },
            onClick: () => setDetailId(record.id),
          })}
        />
      </Card>

      {detailId && (
        <Spin spinning={detailLoading}>
          <Row gutter={[16, 16]} style={{ marginTop: 24 }}>
            <Col span={24}>
              <Row justify="space-between" align="middle">
                <Col>
                  <Space>
                    <Title level={5} style={{ margin: 0 }}>
                      回测详情 - {detail?.name || ''}
                    </Title>
                    {detail && (() => {
                      const s = statusMap[detail.status] || { color: 'default', text: detail.status, icon: null };
                      return <Tag icon={s.icon} color={s.color}>{s.text}</Tag>;
                    })()}
                  </Space>
                </Col>
                <Col>
                  <Button type="link" onClick={() => setDetailId(null)}>关闭</Button>
                </Col>
              </Row>
            </Col>
          </Row>

          {renderTaskConfig()}
          {renderProgress()}

          {detail?.status === 'completed' && (
            <>
              <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
                <Col xs={24} sm={12} md={8} lg={4}>
                  <Card>
                    <Statistic
                      title="年化收益"
                      value={metrics.annualized_return != null ? (metrics.annualized_return * 100).toFixed(2) : '-'}
                      suffix="%"
                      valueStyle={{ color: (metrics.annualized_return || 0) >= 0 ? '#cf1322' : '#3f8600' }}
                      prefix={(metrics.annualized_return || 0) >= 0 ? <ArrowUpOutlined /> : <ArrowDownOutlined />}
                    />
                  </Card>
                </Col>
                <Col xs={24} sm={12} md={8} lg={4}>
                  <Card>
                    <Statistic
                      title="夏普比率"
                      value={metrics.sharpe_ratio?.toFixed(2) ?? '-'}
                      valueStyle={{ color: '#1677ff' }}
                    />
                  </Card>
                </Col>
                <Col xs={24} sm={12} md={8} lg={4}>
                  <Card>
                    <Statistic
                      title="最大回撤"
                      value={metrics.max_drawdown != null ? (metrics.max_drawdown * 100).toFixed(2) : '-'}
                      suffix="%"
                      valueStyle={{ color: '#cf1322' }}
                    />
                  </Card>
                </Col>
                <Col xs={24} sm={12} md={8} lg={4}>
                  <Card>
                    <Statistic
                      title="信息比率"
                      value={metrics.information_ratio?.toFixed(2) ?? '-'}
                      valueStyle={{ color: '#722ed1' }}
                    />
                  </Card>
                </Col>
                <Col xs={24} sm={12} md={8} lg={4}>
                  <Card>
                    <Statistic
                      title="Calmar比率"
                      value={metrics.calmar_ratio?.toFixed(2) ?? '-'}
                      valueStyle={{ color: '#13c2c2' }}
                    />
                  </Card>
                </Col>
                <Col xs={24} sm={12} md={8} lg={4}>
                  <Card>
                    <Statistic
                      title="超额收益"
                      value={metrics.excess_return != null ? (metrics.excess_return * 100).toFixed(2) : '-'}
                      suffix="%"
                      valueStyle={{ color: (metrics.excess_return || 0) >= 0 ? '#cf1322' : '#3f8600' }}
                    />
                  </Card>
                </Col>
              </Row>

              <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
                <Col span={24}>
                  <Card title="净值曲线（策略 vs 基准）">
                    <ReactECharts option={navChartOption} style={{ height: 360 }} />
                  </Card>
                </Col>
              </Row>

              <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
                <Col span={24}>
                  <Card title="月度收益热力图">
                    {navList.length > 0 ? (
                      <ReactECharts option={buildHeatmapOption()} style={{ height: 300 }} />
                    ) : (
                      <div style={{ textAlign: 'center', padding: 40, color: '#666' }}>暂无数据</div>
                    )}
                  </Card>
                </Col>
              </Row>

              {Object.keys(groupNavData).length > 0 && (
                <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
                  <Col span={24}>
                    <Card title="分层回测（按预测分数分组）">
                      <ReactECharts option={(() => {
                        const groupKeys = Object.keys(groupNavData).filter(k => k !== 'long_short').sort();
                        const longShort = groupNavData['long_short'] || {};
                        const allDates = groupKeys.length > 0
                          ? Object.keys(groupNavData[groupKeys[0]] || {}).sort()
                          : [];

                        const groupColors = [
                          '#cf1322', '#e84749', '#fa8c16', '#fadb14', '#52c41a',
                          '#13c2c2', '#1677ff', '#722ed1', '#eb2f96', '#8c8c8c',
                        ];

                        const series = groupKeys.map((gk, idx) => ({
                          name: `第${idx + 1}组`,
                          type: 'line' as const,
                          data: allDates.map(d => groupNavData[gk]?.[d] ?? null),
                          smooth: true,
                          showSymbol: false,
                          lineStyle: { width: 2, color: groupColors[idx % groupColors.length] },
                        }));

                        if (Object.keys(longShort).length > 0) {
                          series.push({
                            name: '多空收益',
                            type: 'line' as const,
                            data: allDates.map(d => longShort[d] ?? null),
                            smooth: true,
                            showSymbol: false,
                            lineStyle: { width: 2.5, color: '#1677ff' },
                          });
                        }

                        return {
                          tooltip: {
                            trigger: 'axis' as const,
                            axisPointer: { type: 'cross' as const },
                          },
                          legend: {
                            data: [...groupKeys.map((_, i) => `第${i + 1}组`), '多空收益'],
                            textStyle: { color: '#ccc' },
                          },
                          grid: { left: 60, right: 30, top: 50, bottom: 30 },
                          xAxis: {
                            type: 'category' as const,
                            data: allDates,
                            axisLabel: { color: '#999' },
                          },
                          yAxis: {
                            type: 'value' as const,
                            scale: true,
                            axisLabel: { color: '#999' },
                            splitLine: { lineStyle: { color: '#303030' } },
                          },
                          series,
                        };
                      })()} style={{ height: 400 }} />
                    </Card>
                  </Col>
                </Row>
              )}

              <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
                <Col span={24}>
                  <Card title="调仓记录">
                    <Input.Search
                      placeholder="按代码或名称搜索"
                      allowClear
                      value={tradeSearch}
                      onChange={(e) => setTradeSearch(e.target.value)}
                      style={{ marginBottom: 12, width: 240 }}
                    />
                    <Table
                      columns={tradeColumns}
                      dataSource={trades.filter((r: any) => {
                        if (!tradeSearch) return true;
                        const kw = tradeSearch.toLowerCase();
                        return (
                          (r.ts_code || '').toLowerCase().includes(kw) ||
                          (r.stock_name || '').toLowerCase().includes(kw)
                        );
                      })}
                      rowKey={(r: any) => `${r.trade_date}-${r.ts_code}-${r.direction}`}
                      pagination={{ pageSize: 20, showSizeChanger: true }}
                      size="small"
                      scroll={{ x: 700 }}
                    />
                  </Card>
                </Col>
              </Row>
            </>
          )}
        </Spin>
      )}

      {mounted && <Modal
        title="新建回测"
        open={createOpen}
        onCancel={() => { setCreateOpen(false); form.resetFields(); }}
        onOk={() => form.submit()}
        confirmLoading={runMutation.isPending}
        width={640}
        forceRender
      >
        <Form
          form={form}
          layout="vertical"
          onFinish={handleCreate}
          initialValues={{
            strategy_type: 'top_k',
            top_k: 30,
            n_groups: 5,
            commission_rate: 0.0003,
            slippage: 0.002,
            stamp_duty: 0.001,
            benchmark: 'hs300',
          }}
        >
          <Row gutter={16}>
            <Col span={12}>
              <Form.Item name="name" label="任务名称" rules={[{ required: true, message: '请输入' }]}>
                <Input placeholder="例如：LightGBM TopK回测" />
              </Form.Item>
            </Col>
            <Col span={12}>
              <Form.Item name="model_id" label="选择模型" rules={[{ required: true, message: '请选择' }]}>
                <Select placeholder="选择模型">
                  {models.map((m: any) => (
                    <Select.Option key={m.id} value={m.id}>
                      {m.name || `模型 #${m.id}`}
                    </Select.Option>
                  ))}
                </Select>
              </Form.Item>
            </Col>
          </Row>

          <Row gutter={16}>
            <Col span={12}>
              <Form.Item name="strategy_type" label="策略类型">
                <Select>
                  <Select.Option value="top_k">TopK 选股</Select.Option>
                  <Select.Option value="industry_neutral">行业中性</Select.Option>
                </Select>
              </Form.Item>
            </Col>
            <Col span={12}>
              <Form.Item name="dateRange" label="时间范围" rules={[{ required: true, message: '请选择' }]}>
                <RangePicker style={{ width: '100%' }} />
              </Form.Item>
            </Col>
          </Row>

          <Row gutter={16}>
            <Col span={8}>
              <Form.Item name="top_k" label="TopK 数量">
                <InputNumber min={5} max={100} style={{ width: '100%' }} />
              </Form.Item>
            </Col>
            <Col span={8}>
              <Form.Item name="n_groups" label="分层组数">
                <InputNumber min={3} max={10} style={{ width: '100%' }} />
              </Form.Item>
            </Col>
            <Col span={8}>
              <Form.Item name="benchmark" label="基准">
                <Select>
                  <Select.Option value="hs300">沪深300</Select.Option>
                  <Select.Option value="zz500">中证500</Select.Option>
                  <Select.Option value="zz1000">中证1000</Select.Option>
                </Select>
              </Form.Item>
            </Col>
          </Row>

          <Row gutter={16}>
            <Col span={8}>
              <Form.Item name="commission_rate" label="手续费率">
                <InputNumber min={0} max={0.01} step={0.0001} style={{ width: '100%' }} />
              </Form.Item>
            </Col>
            <Col span={8}>
              <Form.Item name="slippage" label="滑点">
                <InputNumber min={0} max={0.01} step={0.001} style={{ width: '100%' }} />
              </Form.Item>
            </Col>
            <Col span={8}>
              <Form.Item name="stamp_duty" label="印花税">
                <InputNumber min={0} max={0.01} step={0.0005} style={{ width: '100%' }} />
              </Form.Item>
            </Col>
          </Row>
          <Row gutter={16}>
            <Col span={8}>
              <Form.Item name="regenerate_predictions" label="重新生成预测" valuePropName="checked"
                tooltip="勾选后将清除旧预测数据并重新生成，用于模型更新或修复后的重新回测">
                <Switch />
              </Form.Item>
            </Col>
          </Row>
        </Form>
      </Modal>}
    </div>
  );
}
