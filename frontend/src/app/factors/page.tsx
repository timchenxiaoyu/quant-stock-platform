'use client';

import React, { useState, useEffect } from 'react';
import {
  App,
  Card,
  Row,
  Col,
  Table,
  Button,
  Space,
  Tag,
  Typography,
  Modal,
  Form,
  Input,
  Select,
  Statistic,
  Popconfirm,
  Empty,
} from 'antd';
import {
  PlusOutlined,
  LineChartOutlined,
  DeleteOutlined,
  ExperimentOutlined,
} from '@ant-design/icons';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import ReactECharts from 'echarts-for-react';
import { factorApi } from '@/services/api';

const { Title, Text } = Typography;
const { TextArea } = Input;

const CATEGORY_OPTIONS = [
  { label: '技术因子', value: 'technical' },
  { label: '基本面因子', value: 'fundamental' },
  { label: '自定义因子', value: 'custom' },
];

const CATEGORY_MAP: Record<string, { label: string; color: string }> = {
  technical: { label: '技术因子', color: 'blue' },
  fundamental: { label: '基本面因子', color: 'green' },
  custom: { label: '自定义因子', color: 'purple' },
};

export default function FactorsPage() {
  const { message } = App.useApp();
  const queryClient = useQueryClient();
  const [category, setCategory] = useState<string | undefined>(undefined);
  const [createOpen, setCreateOpen] = useState(false);
  const [analysisResult, setAnalysisResult] = useState<any>(null);
  const [analyzingId, setAnalyzingId] = useState<number | null>(null);
  const [form] = Form.useForm();
  const [mounted, setMounted] = useState(false);
  useEffect(() => { setMounted(true); }, []);

  const { data: factorsData, isLoading } = useQuery({
    queryKey: ['factors', category],
    queryFn: () => factorApi.getFactors({ category: category || undefined }),
  });

  const createMutation = useMutation({
    mutationFn: factorApi.createFactor,
    onSuccess: () => {
      message.success('因子创建成功');
      setCreateOpen(false);
      form.resetFields();
      queryClient.invalidateQueries({ queryKey: ['factors'] });
    },
    onError: () => message.error('因子创建失败'),
  });

  const deleteMutation = useMutation({
    mutationFn: (id: number) => factorApi.deleteFactor(id),
    onSuccess: () => {
      message.success('因子已删除');
      queryClient.invalidateQueries({ queryKey: ['factors'] });
    },
    onError: () => message.error('删除失败'),
  });

  const analyzeMutation = useMutation({
    mutationFn: ({ id, params }: { id: number; params: any }) => factorApi.analyzeFactor(id, params),
    onSuccess: (data: any) => {
      const result = data?.data || data;
      if (result?.error) {
        message.error(`因子分析失败：${result.error}`);
        setAnalyzingId(null);
        return;
      }
      setAnalysisResult(result);
      setAnalyzingId(null);
      message.success('因子分析完成');
    },
    onError: (err: any) => {
      setAnalyzingId(null);
      const msg = err?.response?.data?.message || err?.message || '因子分析失败';
      message.error(msg);
    },
  });

  const factors = (factorsData as any)?.data?.items || (factorsData as any)?.items || (factorsData as any)?.data || [];

  const handleAnalyze = (id: number) => {
    setAnalyzingId(id);
    analyzeMutation.mutate({ id, params: {} });
  };

  const columns = [
    { title: '名称', dataIndex: 'name', key: 'name', width: 140, render: (v: string) => <Text strong>{v}</Text> },
    {
      title: '表达式',
      dataIndex: 'expression',
      key: 'expression',
      width: 240,
      ellipsis: true,
      render: (v: string) => <code style={{ fontSize: 12, color: '#d89614' }}>{v}</code>,
    },
    {
      title: '分类',
      dataIndex: 'category',
      key: 'category',
      width: 100,
      render: (v: string) => {
        const cat = CATEGORY_MAP[v] || { label: v, color: 'default' };
        return <Tag color={cat.color}>{cat.label}</Tag>;
      },
    },
    {
      title: 'IC',
      dataIndex: 'ic_mean',
      key: 'ic_mean',
      width: 90,
      render: (v: number) => v != null ? v.toFixed(4) : '-',
    },
    {
      title: 'ICIR',
      dataIndex: 'icir',
      key: 'icir',
      width: 90,
      render: (v: number) => v != null ? v.toFixed(4) : '-',
    },
    {
      title: 'RankIC',
      dataIndex: 'rank_ic_mean',
      key: 'rank_ic_mean',
      width: 90,
      render: (v: number) => v != null ? v.toFixed(4) : '-',
    },
    {
      title: 'RankICIR',
      dataIndex: 'rank_icir',
      key: 'rank_icir',
      width: 100,
      render: (v: number) => v != null ? v.toFixed(4) : '-',
    },
    {
      title: '操作',
      key: 'action',
      width: 140,
      render: (_: any, record: any) => (
        <Space>
          <Button
            type="link"
            size="small"
            icon={<LineChartOutlined />}
            loading={analyzingId === record.id}
            onClick={() => handleAnalyze(record.id)}
          >
            分析
          </Button>
          <Popconfirm title="确认删除该因子？" onConfirm={() => deleteMutation.mutate(record.id)}>
            <Button type="link" size="small" danger icon={<DeleteOutlined />}>
              删除
            </Button>
          </Popconfirm>
        </Space>
      ),
    },
  ];

  const icSeriesOption = analysisResult?.ic_series
    ? {
        tooltip: { trigger: 'axis' as const },
        grid: { left: 60, right: 20, top: 40, bottom: 30 },
        xAxis: {
          type: 'category' as const,
          data: analysisResult.ic_series.dates || [],
        },
        yAxis: { type: 'value' as const, name: 'IC' },
        series: [
          {
            name: 'IC',
            type: 'bar',
            data: analysisResult.ic_series.values || [],
            itemStyle: {
              color: (params: any) => (params.value >= 0 ? '#cf1322' : '#3f8600'),
            },
          },
          {
            name: 'IC均值',
            type: 'line',
            data: analysisResult.ic_series.ma || analysisResult.ic_series.values?.map(() => analysisResult.ic_mean),
            lineStyle: { color: '#1677ff', width: 2 },
            itemStyle: { color: '#1677ff' },
            smooth: true,
          },
        ],
      }
    : null;

  const groupReturnOption = analysisResult?.group_returns
    ? (() => {
        const gr = analysisResult.group_returns;
        // 后端返回 {group_1: float, ..., group_5: float} 各组平均收益
        const groups = Object.keys(gr).sort();
        const values = groups.map((k) => +(gr[k] * 100).toFixed(4));
        return {
          tooltip: { trigger: 'axis' as const, formatter: '{b}: {c}%' },
          grid: { left: 60, right: 20, top: 40, bottom: 30 },
          xAxis: { type: 'category' as const, data: groups },
          yAxis: { type: 'value' as const, name: '平均收益(%)' },
          series: [
            {
              name: '分组平均收益',
              type: 'bar',
              data: values,
              itemStyle: {
                color: (params: any) => (params.value >= 0 ? '#cf1322' : '#3f8600'),
              },
              label: { show: true, position: 'top' as const, formatter: '{c}%' },
            },
          ],
        };
      })()
    : null;

  return (
    <div>
      <Title level={4} style={{ marginBottom: 24 }}>因子分析</Title>

      <Row gutter={[16, 16]}>
        <Col span={24}>
          <Card>
            <Row justify="space-between" align="middle">
              <Col>
                <Space>
                  <Button type="primary" icon={<PlusOutlined />} onClick={() => setCreateOpen(true)}>
                    新建因子
                  </Button>
                  <Select
                    placeholder="分类过滤"
                    allowClear
                    style={{ width: 150 }}
                    value={category}
                    onChange={setCategory}
                    options={CATEGORY_OPTIONS}
                  />
                </Space>
              </Col>
              <Col>
                <Space>
                  <ExperimentOutlined />
                  <Text type="secondary">共 {factors.length} 个因子</Text>
                </Space>
              </Col>
            </Row>
          </Card>
        </Col>
      </Row>

      <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
        <Col span={24}>
          <Card title="因子列表">
            <Table
              columns={columns}
              dataSource={factors}
              rowKey="id"
              loading={isLoading}
              size="middle"
              pagination={{ pageSize: 10, showTotal: (t) => `共 ${t} 条` }}
            />
          </Card>
        </Col>
      </Row>

      {analysisResult && (
        <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
          <Col xs={24} md={8}>
            <Card>
              <Statistic title="IC 均值" value={analysisResult.ic_mean ?? analysisResult.ic ?? '-'} precision={4} />
            </Card>
          </Col>
          <Col xs={24} md={8}>
            <Card>
              <Statistic title="ICIR" value={analysisResult.icir ?? '-'} precision={4} />
            </Card>
          </Col>
          <Col xs={24} md={8}>
            <Card>
              <Statistic title="RankIC" value={analysisResult.rank_ic_mean ?? analysisResult.rank_ic ?? '-'} precision={4} />
            </Card>
          </Col>

          {icSeriesOption && (
            <Col span={24}>
              <Card title="IC 时间序列">
                <ReactECharts option={icSeriesOption} style={{ height: 320 }} />
              </Card>
            </Col>
          )}

          {groupReturnOption && (
            <Col span={24}>
              <Card title="分组平均收益">
                <ReactECharts option={groupReturnOption} style={{ height: 320 }} />
              </Card>
            </Col>
          )}

          {!icSeriesOption && !groupReturnOption && (
            <Col span={24}>
              <Card>
                <Empty description="暂无图表数据" />
              </Card>
            </Col>
          )}
        </Row>
      )}

      {mounted && <Modal
        title="新建因子"
        open={createOpen}
        onCancel={() => {
          setCreateOpen(false);
          form.resetFields();
        }}
        onOk={() => form.submit()}
        confirmLoading={createMutation.isPending}
        width={560}
        forceRender
      >
        <Form
          form={form}
          layout="vertical"
          onFinish={(values) => createMutation.mutate(values)}
          style={{ marginTop: 16 }}
        >
          <Form.Item name="name" label="因子名称" rules={[{ required: true, message: '请输入因子名称' }]}>
            <Input placeholder="例如：alpha_001" />
          </Form.Item>
          <Form.Item name="category" label="分类" rules={[{ required: true, message: '请选择分类' }]}>
            <Select placeholder="选择因子分类" options={CATEGORY_OPTIONS} />
          </Form.Item>
          <Form.Item name="expression" label="Qlib 表达式" rules={[{ required: true, message: '请输入表达式' }]}>
            <TextArea
              rows={3}
              placeholder="例如：Ref($close, -1) / $close - 1"
              style={{ fontFamily: 'monospace' }}
            />
          </Form.Item>
          <div style={{ marginBottom: 16, padding: '8px 12px', background: 'var(--ant-color-fill-quaternary, #f5f5f5)', borderRadius: 6, fontSize: 12 }}>
            <div style={{ fontWeight: 600, marginBottom: 6 }}>可用字段</div>
            <div style={{ marginBottom: 4 }}>
              <span style={{ color: '#1677ff', marginRight: 4 }}>行情：</span>
              {['$close','$open','$high','$low','$volume','$amount'].map(f => (
                <code key={f} style={{ marginRight: 6, background: 'rgba(22,119,255,0.08)', padding: '1px 4px', borderRadius: 3 }}>{f}</code>
              ))}
            </div>
            <div style={{ marginBottom: 4 }}>
              <span style={{ color: '#52c41a', marginRight: 4 }}>估值：</span>
              {['$pe','$pb','$ps','$total_mv','$circ_mv','$turnover_rate'].map(f => (
                <code key={f} style={{ marginRight: 6, background: 'rgba(82,196,26,0.08)', padding: '1px 4px', borderRadius: 3 }}>{f}</code>
              ))}
            </div>
            <div>
              <span style={{ color: '#fa8c16', marginRight: 4 }}>财务：</span>
              {['$roe','$roa','$grossprofit_margin','$netprofit_margin','$basic_eps','$tr_yoy','$netprofit_yoy','$debt_to_assets'].map(f => (
                <code key={f} style={{ marginRight: 6, background: 'rgba(250,140,22,0.08)', padding: '1px 4px', borderRadius: 3 }}>{f}</code>
              ))}
              <span style={{ color: '#8c8c8c', fontSize: 11 }}>（需先同步财务指标）</span>
            </div>
          </div>
          <Form.Item name="description" label="描述">
            <TextArea rows={2} placeholder="因子描述（可选）" />
          </Form.Item>
        </Form>
      </Modal>}
    </div>
  );
}
