'use client';

import React, { useState, useEffect } from 'react';
import { useRouter } from 'next/navigation';
import {
  App, Card, Table, Button, Modal, Form, Select, DatePicker, Input, Tabs, Tag, Space, Row, Col, Statistic, Popconfirm,
  Drawer, Descriptions, Steps, Alert, Spin, Segmented, Checkbox, Collapse,
  InputNumber, theme,
} from 'antd';
import { PlusOutlined, CheckCircleOutlined, ReloadOutlined, DeleteOutlined, StopOutlined } from '@ant-design/icons';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { modelApi, dataApi } from '@/services/api';
import dayjs from 'dayjs';
import ReactECharts from 'echarts-for-react';

const { RangePicker } = DatePicker;

const FACTOR_OPTIONS = [
  { label: '动量', value: 'momentum' },
  { label: '波动率', value: 'volatility' },
  { label: '估值', value: 'valuation' },
  { label: '质量', value: 'quality' },
  { label: '流动性', value: 'liquidity' },
  { label: '技术指标', value: 'technical' },
];

const MODEL_TYPE_TAG: Record<string, { color: string; label: string }> = {
  tsgru_lgb: { color: 'purple', label: 'TSGRU+LGB' },
  lightgbm: { color: 'blue', label: 'LightGBM' },
  xgboost: { color: 'cyan', label: 'XGBoost' },
  catboost: { color: 'geekblue', label: 'CatBoost' },
  tsgru: { color: 'orange', label: 'TSGRU' },
};

const LABEL_PRESETS = [
  { label: '1日收益率', value: 'ret_1d', expr: 'Ref($close, -2)/Ref($close, -1) - 1' },
  { label: '3日收益率', value: 'ret_3d', expr: 'Ref($close, -4)/Ref($close, -1) - 1' },
  { label: '5日收益率 (默认)', value: 'ret_5d', expr: 'Ref($close, -6)/Ref($close, -1) - 1' },
  { label: '10日收益率', value: 'ret_10d', expr: 'Ref($close, -11)/Ref($close, -1) - 1' },
  { label: '20日收益率', value: 'ret_20d', expr: 'Ref($close, -21)/Ref($close, -1) - 1' },
];

const TRAIN_MODE_TAG: Record<string, { color: string; label: string }> = {
  single: { color: 'blue', label: '单次训练' },
  walk_forward: { color: 'green', label: 'Walk-Forward' },
};

const HEALTH_TAG: Record<string, { color: string; label: string }> = {
  healthy: { color: 'green', label: '健康' },
  degrading: { color: 'orange', label: '衰退中' },
  stale: { color: 'red', label: '已失效' },
};

export default function ModelsPage() {
  const { message } = App.useApp();
  const { token } = theme.useToken();
  const router = useRouter();
  const [trainModalOpen, setTrainModalOpen] = useState(false);
  const [trainMode, setTrainMode] = useState<'single' | 'ensemble'>('single');
  const [rerunningId, setRerunningId] = useState<number | null>(null);
  const [selectedTaskId, setSelectedTaskId] = useState<number | null>(null);
  const [rerunTask, setRerunTask] = useState<any>(null);
  const [form] = Form.useForm();
  const [ensembleForm] = Form.useForm();
  const [rerunForm] = Form.useForm();
  const [wfPreview, setWfPreview] = useState<any[]>([]);
  const [mounted, setMounted] = useState(false);
  useEffect(() => { setMounted(true); }, []);
  const queryClient = useQueryClient();

  const { data: syncStatus } = useQuery({ queryKey: ['sync-status'], queryFn: dataApi.getSyncStatus });
  const lastTradeDate = (syncStatus as any)?.data?.last_sync_date
    ? dayjs((syncStatus as any).data.last_sync_date)
    : dayjs().subtract(1, 'day');

  const { data: models, isLoading: modelsLoading } = useQuery({
    queryKey: ['models'],
    queryFn: () => modelApi.getModels({ page_size: 50 }),
  });

  const { data: trains } = useQuery({
    queryKey: ['trains'],
    queryFn: () => modelApi.getTrainTasks({ page_size: 50 }),
    refetchInterval: 5000,
  });


  const trainMutation = useMutation({
    mutationFn: modelApi.trainModel,
    onSuccess: () => {
      message.success('训练任务已提交');
      setTrainModalOpen(false);
      form.resetFields();
      queryClient.invalidateQueries({ queryKey: ['trains'] });
    },
    onError: () => message.error('提交失败'),
  });

  const ensembleMutation = useMutation({
    mutationFn: modelApi.trainEnsemble,
    onSuccess: () => {
      message.success('组合模型训练任务已提交');
      setTrainModalOpen(false);
      ensembleForm.resetFields();
      queryClient.invalidateQueries({ queryKey: ['trains'] });
    },
    onError: () => message.error('提交失败'),
  });

  const wfMutation = useMutation({
    mutationFn: modelApi.trainWalkForward,
    onSuccess: (res: any) => {
      message.success(`Walk-Forward 训练已提交 (${res?.data?.n_windows || '?'} 个窗口)`);
      setTrainModalOpen(false);
      form.resetFields();
      setWfPreview([]);
      queryClient.invalidateQueries({ queryKey: ['trains'] });
    },
    onError: () => message.error('提交失败'),
  });

  const activateMutation = useMutation({
    mutationFn: (id: number) => modelApi.activateModel(id),
    onSuccess: () => {
      message.success('已设置为活跃模型');
      queryClient.invalidateQueries({ queryKey: ['models'] });
    },
  });

  const rerunMutation = useMutation({
    mutationFn: ({ id, data }: { id: number; data?: any }) => modelApi.rerunTask(id, data),
    onSuccess: () => {
      message.success('已重新提交训练任务');
      setRerunningId(null);
      setRerunTask(null);
      rerunForm.resetFields();
      queryClient.invalidateQueries({ queryKey: ['trains'] });
    },
    onError: () => {
      message.error('重新提交失败');
      setRerunningId(null);
    },
  });

  const cancelMutation = useMutation({
    mutationFn: (id: number) => modelApi.cancelTask(id),
    onSuccess: () => {
      message.success('训练任务已终止');
      queryClient.invalidateQueries({ queryKey: ['trains'] });
      queryClient.invalidateQueries({ queryKey: ['train-detail'] });
    },
    onError: () => message.error('终止失败'),
  });

  const deleteMutation = useMutation({
    mutationFn: (id: number) => modelApi.deleteTask(id),
    onSuccess: () => {
      message.success('训练任务已删除');
      queryClient.invalidateQueries({ queryKey: ['trains'] });
    },
    onError: () => message.error('删除失败'),
  });

  const { data: taskDetail, isLoading: detailLoading } = useQuery({
    queryKey: ['train-detail', selectedTaskId],
    queryFn: () => modelApi.getTrainStatus(selectedTaskId!),
    enabled: !!selectedTaskId,
    refetchInterval: selectedTaskId ? (query => {
      const status = (query.state.data as any)?.data?.status;
      return status === 'running' || status === 'pending' ? 3000 : false;
    }) : false,
  });

  const handleTrain = async () => {
    if (trainMode === 'ensemble') {
      const values = await ensembleForm.validateFields();
      const [trainRange, validRange, testRange] = [values.train_range, values.valid_range, values.test_range];
      const stage1Hp: Record<string, any> = {};
      if (values.s1_hidden_size) stage1Hp.hidden_size = values.s1_hidden_size;
      if (values.s1_n_epochs) stage1Hp.n_epochs = values.s1_n_epochs;
      if (values.s1_lr) stage1Hp.lr = values.s1_lr;
      if (values.s1_scales) stage1Hp.scales = values.s1_scales;

      const stage2Hp: Record<string, any> = {};
      if (values.s2_num_leaves) stage2Hp.num_leaves = values.s2_num_leaves;
      if (values.s2_learning_rate) stage2Hp.learning_rate = values.s2_learning_rate;
      if (values.s2_num_boost_round) stage2Hp.num_boost_round = values.s2_num_boost_round;

      const labelPreset = LABEL_PRESETS.find(p => p.value === values.label_preset);
      ensembleMutation.mutate({
        name: values.name,
        market: values.market,
        train_start: trainRange[0].format('YYYY-MM-DD'),
        train_end: trainRange[1].format('YYYY-MM-DD'),
        valid_start: validRange[0].format('YYYY-MM-DD'),
        valid_end: validRange[1].format('YYYY-MM-DD'),
        test_start: testRange[0].format('YYYY-MM-DD'),
        test_end: testRange[1].format('YYYY-MM-DD'),
        traditional_factors: values.traditional_factors,
        stage1_hyperparams: Object.keys(stage1Hp).length > 0 ? stage1Hp : undefined,
        stage2_hyperparams: Object.keys(stage2Hp).length > 0 ? stage2Hp : undefined,
        label_expr: labelPreset?.expr || undefined,
      });
    } else {
      const values = await form.validateFields();
      const labelPreset = LABEL_PRESETS.find(p => p.value === values.label_preset);

      if (values.walk_forward) {
        const totalRange = values.total_range;
        wfMutation.mutate({
          name: values.name,
          model_type: values.model_type,
          dataset: values.dataset,
          market: values.market,
          wf_config: {
            total_start: totalRange[0].format('YYYY-MM-DD'),
            total_end: totalRange[1].format('YYYY-MM-DD'),
            train_months: values.train_months,
            valid_months: values.valid_months,
            test_months: values.test_months,
            step_months: values.step_months,
          },
          label_expr: labelPreset?.expr || undefined,
        });
      } else {
        const [trainRange, validRange, testRange] = [values.train_range, values.valid_range, values.test_range];
        const hp: Record<string, any> = {};
        const isTree = ['lightgbm', 'xgboost', 'catboost'].includes(values.model_type);
        if (isTree) {
          if (values.hp_learning_rate) hp.learning_rate = values.hp_learning_rate;
          if (values.hp_num_boost_round) hp.num_boost_round = values.hp_num_boost_round;
          if (values.hp_early_stopping_rounds) hp.early_stopping_rounds = values.hp_early_stopping_rounds;
        } else {
          if (values.hp_n_epochs) hp.n_epochs = values.hp_n_epochs;
          if (values.hp_lr) hp.lr = values.hp_lr;
          if (values.hp_batch_size) hp.batch_size = values.hp_batch_size;
          if (values.hp_early_stop) hp.early_stop = values.hp_early_stop;
        }
        trainMutation.mutate({
          name: values.name,
          model_type: values.model_type,
          dataset: values.dataset,
          market: values.market,
          train_start: trainRange[0].format('YYYY-MM-DD'),
          train_end: trainRange[1].format('YYYY-MM-DD'),
          valid_start: validRange[0].format('YYYY-MM-DD'),
          valid_end: validRange[1].format('YYYY-MM-DD'),
          test_start: testRange[0].format('YYYY-MM-DD'),
          test_end: testRange[1].format('YYYY-MM-DD'),
          label_expr: labelPreset?.expr || undefined,
          auto_tune: values.auto_tune || false,
          tune_trials: values.tune_trials || 30,
          hyperparams: Object.keys(hp).length > 0 ? hp : undefined,
        });
      }
    }
  };

  const modelList = (models as any)?.data?.items || [];
  const trainList = (trains as any)?.data?.items || [];

  const statusTagMap: Record<string, { color: string; label: string }> = {
    pending: { color: 'default', label: '排队中' },
    running: { color: 'processing', label: '训练中' },
    success: { color: 'success', label: '成功' },
    failed: { color: 'error', label: '失败' },
    cancelled: { color: 'warning', label: '已终止' },
  };

  const renderModelTypeTag = (v: string) => {
    const t = MODEL_TYPE_TAG[v] || { color: 'blue', label: v };
    return <Tag color={t.color}>{t.label}</Tag>;
  };

  const trainColumns = [
    { title: '名称', dataIndex: 'name', key: 'name', ellipsis: true },
    { title: '模型类型', dataIndex: 'model_type', key: 'model_type', width: 120, render: renderModelTypeTag },
    { title: '数据集', dataIndex: 'dataset', key: 'dataset', width: 90 },
    { title: '市场', dataIndex: 'market', key: 'market', width: 80 },
    {
      title: '模式', dataIndex: 'train_mode', key: 'train_mode', width: 100,
      render: (v: string) => {
        if (v === 'walk_forward') return <Tag color="green">WF</Tag>;
        return null;
      },
    },
    {
      title: '状态', dataIndex: 'status', key: 'status', width: 100,
      render: (v: string) => {
        const t = statusTagMap[v] || { color: 'default', label: v };
        return <Tag color={t.color}>{t.label}</Tag>;
      },
    },
    { title: '创建时间', dataIndex: 'created_at', key: 'created_at', width: 170, render: (v: string) => v?.replace('T', ' ').slice(0, 19) || '-' },
    {
      title: '操作', key: 'action', width: 140,
      render: (_: any, record: any) => (
        <Space size={0}>
          {(record.status === 'running' || record.status === 'pending') && (
            <Popconfirm
              title="确认终止"
              description="将终止训练并尝试保存当前最优模型"
              onConfirm={(e) => {
                e?.stopPropagation();
                cancelMutation.mutate(record.id);
              }}
              onCancel={(e) => e?.stopPropagation()}
              okText="终止"
              cancelText="取消"
              okButtonProps={{ danger: true }}
            >
              <Button
                type="link"
                size="small"
                danger
                icon={<StopOutlined />}
                loading={cancelMutation.isPending && cancelMutation.variables === record.id}
                onClick={(e) => e.stopPropagation()}
              >
                终止
              </Button>
            </Popconfirm>
          )}
          {record.status !== 'running' && record.status !== 'pending' && (
            <Button
              type="link"
              size="small"
              icon={<ReloadOutlined />}
              loading={rerunningId === record.id && rerunMutation.isPending}
              onClick={(e) => {
                e.stopPropagation();
                setRerunTask(record);
                const isEnsemble = record.model_type === 'tsgru_lgb';
                const fields: any = {
                  model_type: record.model_type,
                  dataset: record.dataset,
                  market: record.market,
                  train_range: [dayjs(record.train_start), dayjs(record.train_end)],
                  valid_range: [dayjs(record.valid_start), dayjs(record.valid_end)],
                  test_range: [dayjs(record.test_start), dayjs(record.test_end)],
                  auto_tune: record.auto_tune || false,
                  tune_trials: record.tune_trials || 30,
                };
                if (!isEnsemble && record.train_mode === 'walk_forward' && record.wf_config) {
                  const wc = record.wf_config;
                  fields.walk_forward = true;
                  fields.total_range = [dayjs(wc.total_start), dayjs(wc.total_end)];
                  fields.train_months = wc.train_months;
                  fields.valid_months = wc.valid_months;
                  fields.test_months = wc.test_months;
                  fields.step_months = wc.step_months;
                } else {
                  fields.walk_forward = false;
                }
                if (isEnsemble && record.pipeline_config) {
                  fields.traditional_factors = record.pipeline_config.traditional_factors || ['momentum', 'volatility', 'valuation', 'quality'];
                  const s1 = record.pipeline_config.stage1_hyperparams || {};
                  const s2 = record.pipeline_config.stage2_hyperparams || {};
                  if (s1.hidden_size) fields.s1_hidden_size = s1.hidden_size;
                  if (s1.n_epochs) fields.s1_n_epochs = s1.n_epochs;
                  if (s1.lr) fields.s1_lr = s1.lr;
                  if (s1.scales) fields.s1_scales = Array.isArray(s1.scales) ? s1.scales.join(',') : s1.scales;
                  if (s2.num_leaves) fields.s2_num_leaves = s2.num_leaves;
                  if (s2.learning_rate) fields.s2_learning_rate = s2.learning_rate;
                  if (s2.num_boost_round) fields.s2_num_boost_round = s2.num_boost_round;
                } else if (!isEnsemble && record.hyperparams) {
                  const hp = record.hyperparams;
                  const isTree = ['lightgbm', 'xgboost', 'catboost'].includes(record.model_type);
                  if (isTree) {
                    if (hp.learning_rate != null) fields.hp_learning_rate = hp.learning_rate;
                    if (hp.num_boost_round != null) fields.hp_num_boost_round = hp.num_boost_round;
                    if (hp.early_stopping_rounds != null) fields.hp_early_stopping_rounds = hp.early_stopping_rounds;
                  } else {
                    if (hp.n_epochs != null) fields.hp_n_epochs = hp.n_epochs;
                    if (hp.lr != null) fields.hp_lr = hp.lr;
                    if (hp.batch_size != null) fields.hp_batch_size = hp.batch_size;
                    if (hp.early_stop != null) fields.hp_early_stop = hp.early_stop;
                  }
                }
                rerunForm.setFieldsValue(fields);
              }}
            >
              重新跑
            </Button>
          )}
          <Popconfirm
            title="确认删除"
            description={record.status === 'running' ? '将终止正在运行的任务并删除' : '将删除该训练任务'}
            onConfirm={(e) => {
              e?.stopPropagation();
              deleteMutation.mutate(record.id);
            }}
            onCancel={(e) => e?.stopPropagation()}
            okText="删除"
            cancelText="取消"
            okButtonProps={{ danger: true }}
          >
            <Button
              type="link"
              size="small"
              danger
              icon={<DeleteOutlined />}
              loading={deleteMutation.isPending && deleteMutation.variables === record.id}
              onClick={(e) => e.stopPropagation()}
            >
              删除
            </Button>
          </Popconfirm>
        </Space>
      ),
    },
  ];

  const trainExpandedRow = (record: any) => (
    <div style={{ padding: '4px 0', fontSize: 13, color: '#999' }}>
      <Row gutter={24}>
        <Col span={8}>训练区间: {record.train_start} ~ {record.train_end}</Col>
        <Col span={8}>验证区间: {record.valid_start} ~ {record.valid_end}</Col>
        <Col span={8}>测试区间: {record.test_start} ~ {record.test_end}</Col>
      </Row>
      {record.error_message && (
        <div style={{ marginTop: 8, color: '#ff4d4f' }}>错误信息: {record.error_message}</div>
      )}
    </div>
  );

  const deleteModelMutation = useMutation({
    mutationFn: (id: number) => modelApi.deleteModel(id),
    onSuccess: () => {
      message.success('模型已删除');
      queryClient.invalidateQueries({ queryKey: ['models'] });
    },
    onError: (err: any) => message.error(err?.response?.data?.message || '删除失败'),
  });

  const modelColumns = [
    { title: '名称', dataIndex: 'name', key: 'name', ellipsis: true },
    { title: '类型', dataIndex: 'model_type', key: 'model_type', width: 120, render: renderModelTypeTag },
    { title: '数据集', dataIndex: 'dataset', key: 'dataset', width: 100 },
    { title: '市场', dataIndex: 'market', key: 'market', width: 80 },
    { title: 'IC', dataIndex: 'ic', key: 'ic', width: 80, render: (v: number) => v?.toFixed(4) || '-' },
    { title: 'ICIR', dataIndex: 'icir', key: 'icir', width: 80, render: (v: number) => v?.toFixed(4) || '-' },
    { title: 'RankIC', dataIndex: 'rank_ic', key: 'rank_ic', width: 80, render: (v: number) => v?.toFixed(4) || '-' },
    {
      title: '健康', dataIndex: 'health_status', key: 'health_status', width: 80,
      render: (v: string) => {
        const t = HEALTH_TAG[v] || { color: 'default', label: v || '-' };
        return <Tag color={t.color}>{t.label}</Tag>;
      },
    },
    {
      title: '状态', dataIndex: 'is_active', key: 'is_active', width: 80,
      render: (v: boolean) => v ? <Tag color="green">活跃</Tag> : <Tag>备用</Tag>,
    },
    {
      title: '操作', key: 'action', width: 150,
      render: (_: any, record: any) => (
        <Space size={0}>
          <Button
            type="link"
            size="small"
            icon={<CheckCircleOutlined />}
            disabled={record.is_active}
            onClick={() => activateMutation.mutate(record.id)}
          >
            激活
          </Button>
          {!record.is_active && (
            <Popconfirm
              title="确认删除模型"
              description="将同时删除本地模型文件和关联的预测数据"
              onConfirm={() => deleteModelMutation.mutate(record.id)}
              okText="删除"
              cancelText="取消"
              okButtonProps={{ danger: true }}
            >
              <Button
                type="link"
                size="small"
                danger
                icon={<DeleteOutlined />}
                loading={deleteModelMutation.isPending && deleteModelMutation.variables === record.id}
              >
                删除
              </Button>
            </Popconfirm>
          )}
        </Space>
      ),
    },
  ];


  const tabItems = [
    {
      key: 'trains',
      label: `训练任务 (${trainList.length})`,
      children: (
        <Table
          columns={trainColumns}
          dataSource={trainList}
          rowKey="id"
          size="small"
          pagination={{ pageSize: 15 }}
          expandable={{ expandedRowRender: trainExpandedRow }}
          onRow={(record) => ({
            onClick: () => setSelectedTaskId(record.id),
            style: { cursor: 'pointer' },
          })}
        />
      ),
    },
    {
      key: 'models',
      label: '模型版本',
      children: (
        <Table
          columns={modelColumns}
          dataSource={modelList}
          rowKey="id"
          loading={modelsLoading}
          size="small"
          pagination={{ pageSize: 15 }}
          onRow={(record) => ({
            onClick: () => router.push(`/models/${record.id}`),
            style: { cursor: 'pointer' },
          })}
        />
      ),
    },
  ];

  const renderDrawerContent = () => {
    if (detailLoading) {
      return <div style={{ textAlign: 'center', padding: 60 }}><Spin /></div>;
    }

    const d = (taskDetail as any)?.data;
    if (!d) return null;

    const step = d.celery_progress?.step;
    const mv = d.model_version;
    const isEnsemble = d.model_type === 'tsgru_lgb';
    const isWF = d.train_mode === 'walk_forward';
    const pipelineConfig = d.pipeline_config;

    let stepsItems: { title: string }[];
    let currentStep = 0;

    if (isEnsemble) {
      stepsItems = [
        { title: '排队' },
        { title: 'Stage1 训练' },
        { title: '隐向量提取' },
        { title: '构建因子' },
        { title: 'Stage2 训练' },
        { title: '评估' },
        { title: '预测' },
        { title: d.status === 'failed' ? '失败' : '完成' },
      ];
      if (d.status === 'running') {
        if (step === '初始化组合模型引擎') currentStep = 0;
        else if (step === 'Stage1 训练中 (TSGRU)') currentStep = 1;
        else if (step === '提取隐向量') currentStep = 2;
        else if (step === '构建传统因子') currentStep = 3;
        else if (step === 'Stage2 训练中 (LightGBM)') currentStep = 4;
        else if (step === '评估模型') currentStep = 5;
        else if (step === '生成最新预测') currentStep = 6;
        else currentStep = 1;
      } else if (d.status === 'success') {
        currentStep = 7;
      } else if (d.status === 'failed') {
        currentStep = 7;
      }
    } else {
      stepsItems = [
        { title: '排队中' },
        { title: '初始化' },
        { title: '训练中' },
        { title: '生成预测' },
        { title: d.status === 'failed' ? '失败' : '完成' },
      ];
      if (d.status === 'running') {
        if (step === '初始化模型引擎') currentStep = 1;
        else if (step === '训练中') currentStep = 2;
        else if (step === '生成最新预测') currentStep = 3;
        else currentStep = 2;
      } else if (d.status === 'success') {
        currentStep = 4;
      } else if (d.status === 'failed') {
        currentStep = 4;
      }
    }

    const s1Metrics = d.training_log?.metrics ? Object.fromEntries(
      Object.entries(d.training_log.metrics).filter(([k]) => k.startsWith('s1_'))
    ) : {};
    const s2Metrics = d.training_log?.metrics ? Object.fromEntries(
      Object.entries(d.training_log.metrics).filter(([k]) => k.startsWith('s2_'))
    ) : {};
    const allMetrics = d.training_log?.metrics || {};
    const hasS1 = Object.keys(s1Metrics).length > 0;
    const hasS2 = Object.keys(s2Metrics).length > 0;

    const hasTRAMetrics = Object.keys(allMetrics).some(k => k.startsWith('tra_'));

    const renderTRACharts = (metricsData: Record<string, any>) => {
      const traEntries = Object.entries(metricsData).filter(([k]) => k.startsWith('tra_'));
      if (traEntries.length === 0) return null;

      const labelMap: Record<string, string> = {
        tra_train_IC: '训练 IC', tra_valid_IC: '验证 IC',
        tra_train_ICIR: '训练 ICIR', tra_valid_ICIR: '验证 ICIR',
        tra_train_MSE: '训练 MSE', tra_valid_MSE: '验证 MSE',
        tra_train_MAE: '训练 MAE', tra_valid_MAE: '验证 MAE',
      };
      const colorMap: Record<string, string> = {
        tra_train_IC: '#1890ff', tra_valid_IC: '#52c41a',
        tra_train_ICIR: '#722ed1', tra_valid_ICIR: '#fa8c16',
        tra_train_MSE: '#1890ff', tra_valid_MSE: '#52c41a',
        tra_train_MAE: '#722ed1', tra_valid_MAE: '#fa8c16',
      };

      const icKeys = ['tra_train_IC', 'tra_valid_IC'];
      const icirKeys = ['tra_train_ICIR', 'tra_valid_ICIR'];
      const mseKeys = ['tra_train_MSE', 'tra_valid_MSE'];
      const maeKeys = ['tra_train_MAE', 'tra_valid_MAE'];

      const hasIC = icKeys.some(k => metricsData[k]);
      const hasICIR = icirKeys.some(k => metricsData[k]);
      const hasMSE = mseKeys.some(k => metricsData[k]);
      const hasMAE = maeKeys.some(k => metricsData[k]);

      const makeSeries = (keys: string[], yAxisIndex = 0) =>
        keys.filter(k => metricsData[k]).map(k => ({
          name: labelMap[k] || k,
          type: 'line' as const,
          smooth: true,
          symbol: 'circle',
          symbolSize: 4,
          lineStyle: { width: 2, color: colorMap[k] },
          itemStyle: { color: colorMap[k] },
          yAxisIndex,
          data: metricsData[k],
        }));

      return (
        <>
          {(hasIC || hasICIR) && (
            <div style={{ marginBottom: 20 }}>
              <div style={{ fontWeight: 600, marginBottom: 12 }}>IC / ICIR 曲线</div>
              <ReactECharts
                option={{
                  tooltip: {
                    trigger: 'axis',
                    backgroundColor: 'rgba(255,255,255,0.96)',
                    borderColor: '#e8e8e8',
                    textStyle: { fontSize: 12 },
                    formatter: (params: any) => {
                      const epoch = params[0]?.data?.[0];
                      let html = `<div style="font-weight:600;margin-bottom:4px">Epoch ${epoch}</div>`;
                      params.forEach((p: any) => {
                        html += `<div>${p.marker} ${p.seriesName}: <b>${p.data[1].toFixed(4)}</b></div>`;
                      });
                      return html;
                    },
                  },
                  legend: {
                    data: [...icKeys, ...icirKeys].filter(k => metricsData[k]).map(k => labelMap[k] || k),
                    bottom: 0,
                    textStyle: { fontSize: 11 },
                  },
                  grid: { left: 55, right: 55, top: 15, bottom: 40 },
                  xAxis: {
                    type: 'value',
                    name: 'Epoch',
                    nameTextStyle: { fontSize: 11 },
                    axisLabel: { fontSize: 10 },
                    minInterval: 1,
                  },
                  yAxis: [
                    {
                      type: 'value',
                      name: 'IC',
                      nameTextStyle: { fontSize: 11 },
                      axisLabel: { fontSize: 10, formatter: (v: number) => v.toFixed(2) },
                      scale: true,
                    },
                    ...(hasICIR ? [{
                      type: 'value' as const,
                      name: 'ICIR',
                      nameTextStyle: { fontSize: 11 },
                      axisLabel: { fontSize: 10, formatter: (v: number) => v.toFixed(1) },
                      scale: true,
                    }] : []),
                  ],
                  series: [...makeSeries(icKeys, 0), ...makeSeries(icirKeys, hasICIR ? 1 : 0)],
                }}
                style={{ height: 260 }}
                notMerge
              />
            </div>
          )}

          {(hasMSE || hasMAE) && (
            <div style={{ marginBottom: 20 }}>
              <div style={{ fontWeight: 600, marginBottom: 12 }}>MSE / MAE 曲线</div>
              <ReactECharts
                option={{
                  tooltip: {
                    trigger: 'axis',
                    backgroundColor: 'rgba(255,255,255,0.96)',
                    borderColor: '#e8e8e8',
                    textStyle: { fontSize: 12 },
                    formatter: (params: any) => {
                      const epoch = params[0]?.data?.[0];
                      let html = `<div style="font-weight:600;margin-bottom:4px">Epoch ${epoch}</div>`;
                      params.forEach((p: any) => {
                        html += `<div>${p.marker} ${p.seriesName}: <b>${p.data[1].toFixed(4)}</b></div>`;
                      });
                      return html;
                    },
                  },
                  legend: {
                    data: [...mseKeys, ...maeKeys].filter(k => metricsData[k]).map(k => labelMap[k] || k),
                    bottom: 0,
                    textStyle: { fontSize: 11 },
                  },
                  grid: { left: 55, right: 20, top: 15, bottom: 40 },
                  xAxis: {
                    type: 'value',
                    name: 'Epoch',
                    nameTextStyle: { fontSize: 11 },
                    axisLabel: { fontSize: 10 },
                    minInterval: 1,
                  },
                  yAxis: {
                    type: 'value',
                    name: 'Loss',
                    nameTextStyle: { fontSize: 11 },
                    axisLabel: { fontSize: 10, formatter: (v: number) => v.toFixed(3) },
                    scale: true,
                  },
                  series: [...makeSeries(mseKeys), ...makeSeries(maeKeys)],
                }}
                style={{ height: 260 }}
                notMerge
              />
            </div>
          )}
        </>
      );
    };

    const renderLossChart = (metricsData: Record<string, any>, title: string) => {
      if (Object.keys(metricsData).length === 0) return null;
      return (
        <div style={{ marginBottom: 20 }}>
          <div style={{ fontWeight: 600, marginBottom: 12 }}>{title}</div>
          <ReactECharts
            option={{
              tooltip: {
                trigger: 'axis',
                backgroundColor: 'rgba(255,255,255,0.96)',
                borderColor: '#e8e8e8',
                textStyle: { fontSize: 12 },
              },
              legend: {
                data: Object.keys(metricsData),
                bottom: 0,
                textStyle: { fontSize: 11 },
              },
              grid: { left: 50, right: 20, top: 10, bottom: 40 },
              xAxis: {
                type: 'value',
                name: 'Iteration',
                nameTextStyle: { fontSize: 11 },
                axisLabel: { fontSize: 10 },
              },
              yAxis: {
                type: 'value',
                name: 'Loss',
                nameTextStyle: { fontSize: 11 },
                axisLabel: { fontSize: 10 },
                scale: true,
              },
              series: Object.entries(metricsData).map(([name, data]: [string, any]) => ({
                name,
                type: 'line',
                smooth: true,
                symbol: 'none',
                lineStyle: { width: 1.5 },
                data: data,
              })),
            }}
            style={{ height: 220 }}
            notMerge
          />
        </div>
      );
    };

    return (
      <div>
        <div style={{ marginBottom: 20 }}>
          <Tag color={statusTagMap[d.status]?.color || 'default'} style={{ fontSize: 14, padding: '2px 12px' }}>
            {statusTagMap[d.status]?.label || d.status}
          </Tag>
          {isEnsemble && <Tag color="purple" style={{ fontSize: 14, padding: '2px 12px' }}>组合模型</Tag>}
          {isWF && <Tag color="green" style={{ fontSize: 14, padding: '2px 12px' }}>Walk-Forward</Tag>}
          {d.auto_tune && <Tag color="orange" style={{ fontSize: 14, padding: '2px 12px' }}>自动调参</Tag>}
          <span style={{ fontSize: 18, fontWeight: 600, marginLeft: 8 }}>{d.name}</span>
        </div>

        <Descriptions column={2} size="small" bordered style={{ marginBottom: 20 }}>
          <Descriptions.Item label="模型类型">{renderModelTypeTag(d.model_type)}</Descriptions.Item>
          <Descriptions.Item label="数据集">{d.dataset}</Descriptions.Item>
          <Descriptions.Item label="市场">{d.market}</Descriptions.Item>
          <Descriptions.Item label="创建时间">{d.created_at?.replace('T', ' ').slice(0, 19)}</Descriptions.Item>
          {isEnsemble && pipelineConfig?.traditional_factors && (
            <Descriptions.Item label="传统因子" span={2}>
              {pipelineConfig.traditional_factors.map((f: string) => (
                <Tag key={f} style={{ marginBottom: 2 }}>{FACTOR_OPTIONS.find(o => o.value === f)?.label || f}</Tag>
              ))}
            </Descriptions.Item>
          )}
          {d.hyperparams && !isEnsemble && (
            <Descriptions.Item label="超参数" span={2}>
              <code style={{ fontSize: 12 }}>{JSON.stringify(d.hyperparams)}</code>
            </Descriptions.Item>
          )}
        </Descriptions>

        <Descriptions column={1} size="small" bordered style={{ marginBottom: 20 }} title="日期区间">
          <Descriptions.Item label="训练区间">{d.train_start} ~ {d.train_end}</Descriptions.Item>
          <Descriptions.Item label="验证区间">{d.valid_start} ~ {d.valid_end}</Descriptions.Item>
          <Descriptions.Item label="测试区间">{d.test_start} ~ {d.test_end}</Descriptions.Item>
        </Descriptions>

        <div style={{ marginBottom: 20 }}>
          <div style={{ fontWeight: 600, marginBottom: 12 }}>训练进度</div>
          <Steps
            current={currentStep}
            status={d.status === 'failed' ? 'error' : undefined}
            size="small"
            items={stepsItems}
          />
        </div>

        {d.status === 'failed' && d.error_message && (
          <Alert type="error" showIcon message="训练失败" description={d.error_message} style={{ marginBottom: 20 }} />
        )}

        {isEnsemble && (hasS1 || hasS2) ? (
          <>
            {renderLossChart(s1Metrics, 'Stage1 Loss 曲线 (TSGRU)')}
            {renderLossChart(s2Metrics, 'Stage2 Loss 曲线 (LightGBM)')}
          </>
        ) : hasTRAMetrics ? (
          renderTRACharts(allMetrics)
        ) : (
          Object.keys(allMetrics).length > 0 && renderLossChart(allMetrics, '训练 Loss 曲线')
        )}

        {d.training_log?.raw && (
          <details style={{ marginBottom: 20 }}>
            <summary style={{ cursor: 'pointer', fontWeight: 600, marginBottom: 8 }}>原始训练日志</summary>
            <pre style={{
              maxHeight: 200,
              overflow: 'auto',
              background: '#f5f5f5',
              padding: 12,
              borderRadius: 6,
              fontSize: 11,
              lineHeight: 1.6,
              whiteSpace: 'pre-wrap',
              wordBreak: 'break-all',
            }}>
              {d.training_log.raw}
            </pre>
          </details>
        )}

        {d.status === 'success' && mv && (
          <div>
            {isEnsemble && mv.stage1_metrics && (
              <div style={{ marginBottom: 20 }}>
                <div style={{ fontWeight: 600, marginBottom: 12, color: '#8b5cf6' }}>Stage1 独立指标 (TSGRU)</div>
                <Row gutter={16}>
                  <Col span={6}><Statistic title="IC" value={mv.stage1_metrics.ic?.toFixed(4) || '-'} valueStyle={{ fontSize: 14, color: '#8b5cf6' }} /></Col>
                  <Col span={6}><Statistic title="ICIR" value={mv.stage1_metrics.icir?.toFixed(4) || '-'} valueStyle={{ fontSize: 14, color: '#8b5cf6' }} /></Col>
                  <Col span={6}><Statistic title="RankIC" value={mv.stage1_metrics.rank_ic?.toFixed(4) || '-'} valueStyle={{ fontSize: 14, color: '#8b5cf6' }} /></Col>
                  <Col span={6}><Statistic title="RankICIR" value={mv.stage1_metrics.rank_icir?.toFixed(4) || '-'} valueStyle={{ fontSize: 14, color: '#8b5cf6' }} /></Col>
                </Row>
              </div>
            )}

            {mv.wf_summary?.aggregate && (
              <div style={{ marginBottom: 20 }}>
                <div style={{ fontWeight: 600, marginBottom: 12, color: '#52c41a' }}>
                  Walk-Forward 汇总 ({mv.wf_summary.n_windows} 个窗口)
                </div>
                <Row gutter={16}>
                  <Col span={6}><Statistic title="IC均值" value={mv.wf_summary.aggregate.ic_mean?.toFixed(4) || '-'} valueStyle={{ fontSize: 14, color: '#52c41a' }} /></Col>
                  <Col span={6}><Statistic title="IC标准差" value={mv.wf_summary.aggregate.ic_std?.toFixed(4) || '-'} valueStyle={{ fontSize: 14 }} /></Col>
                  <Col span={6}><Statistic title="RankIC均值" value={mv.wf_summary.aggregate.rank_ic_mean?.toFixed(4) || '-'} valueStyle={{ fontSize: 14, color: '#52c41a' }} /></Col>
                  <Col span={6}><Statistic title="RankIC标准差" value={mv.wf_summary.aggregate.rank_ic_std?.toFixed(4) || '-'} valueStyle={{ fontSize: 14 }} /></Col>
                </Row>
                {mv.wf_summary.window_results && (
                  <details style={{ marginTop: 12 }}>
                    <summary style={{ cursor: 'pointer', fontSize: 13, fontWeight: 500 }}>各窗口详情</summary>
                    <div style={{ maxHeight: 200, overflow: 'auto', marginTop: 8 }}>
                      <Table
                        size="small"
                        pagination={false}
                        dataSource={mv.wf_summary.window_results.map((w: any, i: number) => ({ key: i, ...w }))}
                        columns={[
                          { title: '#', dataIndex: 'window_idx', width: 40, render: (v: number) => v + 1 },
                          { title: '测试区间', key: 'test', render: (_: any, r: any) => `${r.test_start} ~ ${r.test_end}` },
                          { title: 'IC', key: 'ic', width: 80, render: (_: any, r: any) => r.metrics?.ic?.toFixed(4) || '-' },
                          { title: 'ICIR', key: 'icir', width: 80, render: (_: any, r: any) => r.metrics?.icir?.toFixed(4) || '-' },
                          { title: 'RankIC', key: 'rank_ic', width: 80, render: (_: any, r: any) => r.metrics?.rank_ic?.toFixed(4) || '-' },
                        ]}
                      />
                    </div>
                  </details>
                )}
              </div>
            )}

            <div style={{ fontWeight: 600, marginBottom: 12 }}>
              {isEnsemble ? '最终指标 (TSGRU + LightGBM)' : isWF ? '最后窗口指标' : '训练结果'}
            </div>
            {d.training_log?.valid_metrics && d.training_log?.test_metrics ? (
              <>
                <Row gutter={16} style={{ marginBottom: 8 }}>
                  <Col span={4} style={{ display: 'flex', alignItems: 'center', fontWeight: 600, color: '#52c41a' }}>验证集</Col>
                  <Col span={5}><Statistic title="IC" value={d.training_log.valid_metrics.ic?.toFixed(4) || '-'} valueStyle={{ fontSize: 14, color: '#52c41a' }} /></Col>
                  <Col span={5}><Statistic title="ICIR" value={d.training_log.valid_metrics.icir?.toFixed(4) || '-'} valueStyle={{ fontSize: 14, color: '#52c41a' }} /></Col>
                  <Col span={5}><Statistic title="RankIC" value={d.training_log.valid_metrics.rank_ic?.toFixed(4) || '-'} valueStyle={{ fontSize: 14, color: '#52c41a' }} /></Col>
                  <Col span={5}><Statistic title="RankICIR" value={d.training_log.valid_metrics.rank_icir?.toFixed(4) || '-'} valueStyle={{ fontSize: 14, color: '#52c41a' }} /></Col>
                </Row>
                <Row gutter={16} style={{ marginBottom: 8 }}>
                  <Col span={4} style={{ display: 'flex', alignItems: 'center', fontWeight: 600, color: '#1677ff' }}>测试集</Col>
                  <Col span={5}><Statistic title="IC" value={d.training_log.test_metrics.ic?.toFixed(4) || '-'} valueStyle={{ fontSize: 14, color: '#1677ff' }} /></Col>
                  <Col span={5}><Statistic title="ICIR" value={d.training_log.test_metrics.icir?.toFixed(4) || '-'} valueStyle={{ fontSize: 14, color: '#1677ff' }} /></Col>
                  <Col span={5}><Statistic title="RankIC" value={d.training_log.test_metrics.rank_ic?.toFixed(4) || '-'} valueStyle={{ fontSize: 14, color: '#1677ff' }} /></Col>
                  <Col span={5}><Statistic title="RankICIR" value={d.training_log.test_metrics.rank_icir?.toFixed(4) || '-'} valueStyle={{ fontSize: 14, color: '#1677ff' }} /></Col>
                </Row>
                {(() => {
                  const vm = d.training_log.valid_metrics;
                  const tm = d.training_log.test_metrics;
                  const icDrop = vm.rank_ic && tm.rank_ic ? ((vm.rank_ic - tm.rank_ic) / Math.abs(vm.rank_ic) * 100).toFixed(1) : null;
                  return icDrop && Number(icDrop) > 20 ? (
                    <Alert type="warning" showIcon style={{ marginBottom: 12 }}
                      message={`RankIC 衰减 ${icDrop}%：验证集 ${vm.rank_ic?.toFixed(4)} → 测试集 ${tm.rank_ic?.toFixed(4)}，模型可能存在过拟合`}
                    />
                  ) : null;
                })()}
              </>
            ) : (
              <Row gutter={16}>
                <Col span={6}><Statistic title="IC" value={mv.ic?.toFixed(4) || '-'} valueStyle={{ fontSize: 16 }} /></Col>
                <Col span={6}><Statistic title="ICIR" value={mv.icir?.toFixed(4) || '-'} valueStyle={{ fontSize: 16 }} /></Col>
                <Col span={6}><Statistic title="RankIC" value={mv.rank_ic?.toFixed(4) || '-'} valueStyle={{ fontSize: 16 }} /></Col>
                <Col span={6}><Statistic title="RankICIR" value={mv.rank_icir?.toFixed(4) || '-'} valueStyle={{ fontSize: 16 }} /></Col>
              </Row>
            )}
            <div style={{ marginTop: 12, fontSize: 12, color: '#999' }}>
              模型版本: {mv.version} | {mv.is_active ? '活跃模型' : '备用模型'}
              {mv.pipeline_type === 'ensemble' && ' | 组合模型'}
              {mv.label_expr && ` | 标签: ${mv.label_expr.substring(0, 40)}`}
              {mv.health_status && mv.health_status !== 'healthy' && (
                <Tag color={HEALTH_TAG[mv.health_status]?.color || 'default'} style={{ marginLeft: 8 }}>
                  {HEALTH_TAG[mv.health_status]?.label || mv.health_status}
                </Tag>
              )}
            </div>
          </div>
        )}
      </div>
    );
  };

  return (
    <div>
      <Card
        title="模型训练"
        extra={<Button type="primary" icon={<PlusOutlined />} onClick={() => setTrainModalOpen(true)}>新建训练</Button>}
      >
        <Tabs items={tabItems} />
      </Card>

      {mounted && <Modal
        title="新建训练任务"
        open={trainModalOpen}
        onOk={handleTrain}
        onCancel={() => { setTrainModalOpen(false); setTrainMode('single'); setWfPreview([]); }}
        confirmLoading={trainMutation.isPending || ensembleMutation.isPending || wfMutation.isPending}
        width={780}
        forceRender
      >
        <div style={{ marginBottom: 20 }}>
          <Segmented
            value={trainMode}
            onChange={(v) => setTrainMode(v as 'single' | 'ensemble')}
            options={[
              { label: '单模型', value: 'single' },
              { label: '组合模型', value: 'ensemble' },
            ]}
            block
          />
        </div>

        <div style={{ display: trainMode === 'single' ? 'block' : 'none' }}>
          <Form form={form} layout="vertical" initialValues={{
            model_type: 'lightgbm',
            dataset: 'Alpha158',
            market: 'csi300',
            label_preset: 'ret_5d',
            auto_tune: false,
            tune_trials: 30,
            walk_forward: false,
            train_range: [dayjs('2015-01-01'), dayjs('2023-12-31')],
            valid_range: [dayjs('2024-01-01'), dayjs('2024-12-31')],
            test_range: [dayjs('2025-01-01'), dayjs('2026-04-30')],
            train_months: 60,
            valid_months: 6,
            test_months: 6,
            step_months: 6,
          }}>
            <Form.Item name="name" label="任务名称" rules={[{ required: true }]}>
              <Input placeholder="例如: LightGBM_CSI300_Alpha158" />
            </Form.Item>
            <Row gutter={16}>
              <Col span={8}>
                <Form.Item name="model_type" label="模型类型" rules={[{ required: true }]}>
                  <Select options={[
                    { label: 'LightGBM', value: 'lightgbm' },
                    { label: 'XGBoost', value: 'xgboost' },
                    { label: 'CatBoost', value: 'catboost' },
                    { label: 'MLP', value: 'mlp' },
                    { label: 'LSTM', value: 'lstm' },
                    { label: 'GRU', value: 'gru' },
                    { label: 'TSGRU', value: 'tsgru' },
                    { label: 'Transformer', value: 'transformer' },
                    { label: 'ALSTM', value: 'alstm' },
                    { label: 'Localformer', value: 'localformer' },
                    { label: 'TRA', value: 'tra' },
                  ]} />
                </Form.Item>
              </Col>
              <Col span={8}>
                <Form.Item name="dataset" label="数据集" rules={[{ required: true }]}>
                  <Select options={[
                    { label: 'Alpha158', value: 'Alpha158' },
                    { label: 'Alpha360', value: 'Alpha360' },
                  ]} />
                </Form.Item>
              </Col>
              <Col span={8}>
                <Form.Item name="market" label="市场" rules={[{ required: true }]}>
                  <Select options={[
                    { label: '沪深300', value: 'csi300' },
                    { label: '中证500', value: 'csi500' },
                    { label: '中证1000', value: 'csi1000' },
                  ]} />
                </Form.Item>
              </Col>
            </Row>
            <Form.Item name="label_preset" label="预测标签">
              <Select options={LABEL_PRESETS.map(p => ({ label: p.label, value: p.value }))} />
            </Form.Item>
            <Form.Item noStyle shouldUpdate={(prev, cur) => prev.walk_forward !== cur.walk_forward}>
              {({ getFieldValue }) => getFieldValue('walk_forward') ? (
                <>
                  <Alert
                    message="Walk-Forward 滚动窗口验证"
                    description="系统将自动生成多组 训练/验证/测试 时间窗口，逐一训练并汇总指标，最终保存最后一个窗口的模型"
                    type="info"
                    showIcon
                    style={{ marginBottom: 16 }}
                  />
                  <Form.Item name="total_range" label="总时间范围" rules={[{ required: true }]}>
                    <RangePicker
                      style={{ width: '100%' }}
                      disabledDate={(current) => current && current.isAfter(lastTradeDate, 'day')}
                      presets={[
                        { label: '近5年', value: [lastTradeDate.subtract(5, 'year'), lastTradeDate] },
                        { label: '近8年', value: [lastTradeDate.subtract(8, 'year'), lastTradeDate] },
                        { label: '近10年', value: [lastTradeDate.subtract(10, 'year'), lastTradeDate] },
                      ]}
                    />
                  </Form.Item>
                  <Row gutter={16}>
                    <Col span={6}>
                      <Form.Item name="train_months" label="训练窗口(月)" rules={[{ required: true }]}>
                        <InputNumber style={{ width: '100%' }} min={12} max={120} />
                      </Form.Item>
                    </Col>
                    <Col span={6}>
                      <Form.Item name="valid_months" label="验证窗口(月)" rules={[{ required: true }]}>
                        <InputNumber style={{ width: '100%' }} min={1} max={24} />
                      </Form.Item>
                    </Col>
                    <Col span={6}>
                      <Form.Item name="test_months" label="测试窗口(月)" rules={[{ required: true }]}>
                        <InputNumber style={{ width: '100%' }} min={1} max={24} />
                      </Form.Item>
                    </Col>
                    <Col span={6}>
                      <Form.Item name="step_months" label="滚动步长(月)" rules={[{ required: true }]}>
                        <InputNumber style={{ width: '100%' }} min={1} max={24} />
                      </Form.Item>
                    </Col>
                  </Row>
                  <Button
                    size="small"
                    onClick={async () => {
                      try {
                        const values = await form.validateFields(['total_range', 'train_months', 'valid_months', 'test_months', 'step_months']);
                        const totalRange = values.total_range;
                        const res: any = await modelApi.previewWalkForward({
                          total_start: totalRange[0].format('YYYY-MM-DD'),
                          total_end: totalRange[1].format('YYYY-MM-DD'),
                          train_months: values.train_months,
                          valid_months: values.valid_months,
                          test_months: values.test_months,
                          step_months: values.step_months,
                        });
                        setWfPreview(res?.data?.windows || []);
                      } catch { /* ignore validation errors */ }
                    }}
                    style={{ marginBottom: 12 }}
                  >
                    预览窗口划分 ({wfPreview.length} 个窗口)
                  </Button>
                  {wfPreview.length > 0 && (
                    <div style={{ maxHeight: 200, overflow: 'auto', background: token.colorFillTertiary, borderRadius: 6, padding: 8, marginBottom: 12, fontSize: 12, color: token.colorText }}>
                      {wfPreview.map((w: any, i: number) => (
                        <div key={i} style={{ marginBottom: 6 }}>
                          <Tag color="blue" style={{ fontSize: 11, marginBottom: 2 }}>#{i + 1}</Tag>
                          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: '0 12px', paddingLeft: 4 }}>
                            <span>训练: {w.train_start} ~ {w.train_end}</span>
                            <span>验证: {w.valid_start} ~ {w.valid_end}</span>
                            <span>测试: {w.test_start} ~ {w.test_end}</span>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </>
              ) : (
                <>
                  <Form.Item name="train_range" label="训练区间" rules={[{ required: true }]}>
                    <RangePicker style={{ width: '100%' }} disabledDate={(c) => c && c.isAfter(lastTradeDate, 'day')} />
                  </Form.Item>
                  <Form.Item name="valid_range" label="验证区间" rules={[{ required: true }]}>
                    <RangePicker style={{ width: '100%' }} disabledDate={(c) => c && c.isAfter(lastTradeDate, 'day')} />
                  </Form.Item>
                  <Form.Item name="test_range" label="测试区间" rules={[{ required: true }]}>
                    <RangePicker style={{ width: '100%' }} disabledDate={(c) => c && c.isAfter(lastTradeDate, 'day')} />
                  </Form.Item>
                </>
              )}
            </Form.Item>
            <Collapse ghost items={[
              {
                key: 'train_params',
                label: <span style={{ fontWeight: 500 }}>训练参数</span>,
                children: (
                  <Form.Item noStyle shouldUpdate={(prev, cur) => prev.model_type !== cur.model_type || prev.auto_tune !== cur.auto_tune}>
                    {({ getFieldValue }) => {
                      const mt = getFieldValue('model_type');
                      const autoTune = getFieldValue('auto_tune');
                      const isTree = ['lightgbm', 'xgboost', 'catboost'].includes(mt);
                      if (autoTune) {
                        return <Alert message="已启用自动调参，超参数将由 Optuna 自动搜索，无需手动设置" type="warning" showIcon />;
                      }
                      return isTree ? (
                        <Row gutter={16}>
                          <Col span={8}><Form.Item name="hp_learning_rate" label="learning_rate"><InputNumber style={{ width: '100%' }} step={0.001} placeholder="0.05" /></Form.Item></Col>
                          <Col span={8}><Form.Item name="hp_num_boost_round" label="num_boost_round"><InputNumber style={{ width: '100%' }} placeholder="1000" /></Form.Item></Col>
                          <Col span={8}><Form.Item name="hp_early_stopping_rounds" label="early_stopping_rounds"><InputNumber style={{ width: '100%' }} placeholder="50" /></Form.Item></Col>
                        </Row>
                      ) : (
                        <Row gutter={16}>
                          <Col span={6}><Form.Item name="hp_n_epochs" label="n_epochs"><InputNumber style={{ width: '100%' }} placeholder="100" /></Form.Item></Col>
                          <Col span={6}><Form.Item name="hp_lr" label="learning_rate"><InputNumber style={{ width: '100%' }} step={0.0001} placeholder="0.001" /></Form.Item></Col>
                          <Col span={6}><Form.Item name="hp_batch_size" label="batch_size"><InputNumber style={{ width: '100%' }} placeholder="2048" /></Form.Item></Col>
                          <Col span={6}><Form.Item name="hp_early_stop" label="early_stop"><InputNumber style={{ width: '100%' }} placeholder="10" /></Form.Item></Col>
                        </Row>
                      );
                    }}
                  </Form.Item>
                ),
              },
              {
                key: 'advanced',
                label: <span style={{ fontWeight: 500 }}>高级选项</span>,
                children: (
                  <>
                    <Row gutter={16} align="middle">
                      <Col span={8}>
                        <Form.Item name="auto_tune" label="自动调参 (Optuna)" valuePropName="checked">
                          <Checkbox>启用</Checkbox>
                        </Form.Item>
                      </Col>
                      <Col span={8}>
                        <Form.Item noStyle shouldUpdate={(prev, cur) => prev.auto_tune !== cur.auto_tune}>
                          {({ getFieldValue }) => getFieldValue('auto_tune') && (
                            <Form.Item name="tune_trials" label="搜索次数">
                              <InputNumber style={{ width: '100%' }} min={10} max={200} placeholder="30" />
                            </Form.Item>
                          )}
                        </Form.Item>
                      </Col>
                    </Row>
                    <Form.Item name="walk_forward" valuePropName="checked" style={{ marginBottom: 8 }}>
                      <Checkbox onChange={() => setWfPreview([])}>
                        Walk-Forward 滚动窗口验证
                      </Checkbox>
                    </Form.Item>
                  </>
                ),
              },
            ]} />
          </Form>
        </div>

        <div style={{ display: trainMode === 'ensemble' ? 'block' : 'none' }}>
          <Form form={ensembleForm} layout="vertical" initialValues={{
            market: 'csi1000',
            label_preset: 'ret_5d',
            traditional_factors: ['momentum', 'volatility', 'valuation', 'quality'],
            train_range: [dayjs('2015-01-01'), dayjs('2023-12-31')],
            valid_range: [dayjs('2024-01-01'), dayjs('2024-12-31')],
            test_range: [dayjs('2025-01-01'), dayjs('2026-04-30')],
          }}>
            <Alert
              message="TSGRU + LightGBM 两阶段组合模型（国金证券方案）"
              description="Stage1: TSGRU 提取时序隐向量 | Stage2: LightGBM 集成隐向量 + 传统因子产出选股因子"
              type="info"
              showIcon
              style={{ marginBottom: 16 }}
            />
            <Form.Item name="name" label="任务名称" rules={[{ required: true }]}>
              <Input placeholder="例如: TSGRU_LGB_CSI1000" />
            </Form.Item>
            <Row gutter={16}>
              <Col span={8}>
                <Form.Item label="组合类型">
                  <Select disabled value="tsgru_lgb" options={[{ label: 'TSGRU + LightGBM', value: 'tsgru_lgb' }]} />
                </Form.Item>
              </Col>
              <Col span={16}>
                <Form.Item name="market" label="市场" rules={[{ required: true }]}>
                  <Select options={[
                    { label: '沪深300', value: 'csi300' },
                    { label: '中证500', value: 'csi500' },
                    { label: '中证1000', value: 'csi1000' },
                  ]} />
                </Form.Item>
              </Col>
            </Row>
            <Form.Item name="label_preset" label="预测标签">
              <Select options={LABEL_PRESETS.map(p => ({ label: p.label, value: p.value }))} />
            </Form.Item>
            <Form.Item name="traditional_factors" label="传统因子" rules={[{ required: true }]}>
              <Checkbox.Group options={FACTOR_OPTIONS} />
            </Form.Item>
            <Form.Item name="train_range" label="训练区间" rules={[{ required: true }]}>
              <RangePicker style={{ width: '100%' }} disabledDate={(c) => c && c.isAfter(lastTradeDate, 'day')} />
            </Form.Item>
            <Form.Item name="valid_range" label="验证区间" rules={[{ required: true }]}>
              <RangePicker style={{ width: '100%' }} disabledDate={(c) => c && c.isAfter(lastTradeDate, 'day')} />
            </Form.Item>
            <Form.Item name="test_range" label="测试区间" rules={[{ required: true }]}>
              <RangePicker style={{ width: '100%' }} disabledDate={(c) => c && c.isAfter(lastTradeDate, 'day')} />
            </Form.Item>

            <Collapse
              ghost
              items={[
                {
                  key: 'stage1',
                  label: <span style={{ fontWeight: 500 }}>Stage1 超参数 (TSGRU)</span>,
                  children: (
                    <Row gutter={16}>
                      <Col span={8}>
                        <Form.Item name="s1_hidden_size" label="hidden_size">
                          <InputNumber style={{ width: '100%' }} placeholder="64" />
                        </Form.Item>
                      </Col>
                      <Col span={8}>
                        <Form.Item name="s1_n_epochs" label="n_epochs">
                          <InputNumber style={{ width: '100%' }} placeholder="100" />
                        </Form.Item>
                      </Col>
                      <Col span={8}>
                        <Form.Item name="s1_lr" label="learning_rate">
                          <InputNumber style={{ width: '100%' }} step={0.0001} placeholder="0.001" />
                        </Form.Item>
                      </Col>
                      <Col span={24}>
                        <Form.Item name="s1_scales" label="scales (时间尺度)">
                          <Input placeholder="1,5,20" />
                        </Form.Item>
                      </Col>
                    </Row>
                  ),
                },
                {
                  key: 'stage2',
                  label: <span style={{ fontWeight: 500 }}>Stage2 超参数 (LightGBM)</span>,
                  children: (
                    <Row gutter={16}>
                      <Col span={8}>
                        <Form.Item name="s2_num_leaves" label="num_leaves">
                          <InputNumber style={{ width: '100%' }} placeholder="210" />
                        </Form.Item>
                      </Col>
                      <Col span={8}>
                        <Form.Item name="s2_learning_rate" label="learning_rate">
                          <InputNumber style={{ width: '100%' }} step={0.001} placeholder="0.0421" />
                        </Form.Item>
                      </Col>
                      <Col span={8}>
                        <Form.Item name="s2_num_boost_round" label="num_boost_round">
                          <InputNumber style={{ width: '100%' }} placeholder="1000" />
                        </Form.Item>
                      </Col>
                    </Row>
                  ),
                },
              ]}
            />
          </Form>
        </div>
      </Modal>}

      {mounted && <Modal
        title="重新跑 - 参数设置"
        open={!!rerunTask}
        forceRender
        onOk={async () => {
          const values = await rerunForm.validateFields();
          const isEnsemble = rerunTask?.model_type === 'tsgru_lgb';
          const isWF = !isEnsemble && values.walk_forward;

          const payload: any = { market: values.market };

          if (isWF) {
            const totalRange = values.total_range;
            payload.train_start = totalRange[0].format('YYYY-MM-DD');
            payload.train_end = totalRange[1].format('YYYY-MM-DD');
            payload.valid_start = totalRange[0].format('YYYY-MM-DD');
            payload.valid_end = totalRange[1].format('YYYY-MM-DD');
            payload.test_start = totalRange[0].format('YYYY-MM-DD');
            payload.test_end = totalRange[1].format('YYYY-MM-DD');
          } else {
            const [trainRange, validRange, testRange] = [values.train_range, values.valid_range, values.test_range];
            payload.train_start = trainRange[0].format('YYYY-MM-DD');
            payload.train_end = trainRange[1].format('YYYY-MM-DD');
            payload.valid_start = validRange[0].format('YYYY-MM-DD');
            payload.valid_end = validRange[1].format('YYYY-MM-DD');
            payload.test_start = testRange[0].format('YYYY-MM-DD');
            payload.test_end = testRange[1].format('YYYY-MM-DD');
          }

          if (!isEnsemble) {
            payload.model_type = values.model_type;
            payload.dataset = values.dataset;
            payload.auto_tune = values.auto_tune || false;
            if (values.auto_tune) payload.tune_trials = values.tune_trials || 30;
            const hp: Record<string, any> = {};
            const isTree = ['lightgbm', 'xgboost', 'catboost'].includes(values.model_type);
            if (isTree) {
              if (values.hp_learning_rate != null) hp.learning_rate = values.hp_learning_rate;
              if (values.hp_num_boost_round != null) hp.num_boost_round = values.hp_num_boost_round;
              if (values.hp_early_stopping_rounds != null) hp.early_stopping_rounds = values.hp_early_stopping_rounds;
            } else {
              if (values.hp_n_epochs != null) hp.n_epochs = values.hp_n_epochs;
              if (values.hp_lr != null) hp.lr = values.hp_lr;
              if (values.hp_batch_size != null) hp.batch_size = values.hp_batch_size;
              if (values.hp_early_stop != null) hp.early_stop = values.hp_early_stop;
            }
            if (Object.keys(hp).length > 0) payload.hyperparams = hp;
          }
          if (isEnsemble) {
            if (values.traditional_factors) payload.traditional_factors = values.traditional_factors;
            const s1Hp: Record<string, any> = {};
            if (values.s1_hidden_size) s1Hp.hidden_size = values.s1_hidden_size;
            if (values.s1_n_epochs) s1Hp.n_epochs = values.s1_n_epochs;
            if (values.s1_lr) s1Hp.lr = values.s1_lr;
            if (values.s1_scales) s1Hp.scales = values.s1_scales;
            const s2Hp: Record<string, any> = {};
            if (values.s2_num_leaves) s2Hp.num_leaves = values.s2_num_leaves;
            if (values.s2_learning_rate) s2Hp.learning_rate = values.s2_learning_rate;
            if (values.s2_num_boost_round) s2Hp.num_boost_round = values.s2_num_boost_round;
            if (Object.keys(s1Hp).length > 0) payload.stage1_hyperparams = s1Hp;
            if (Object.keys(s2Hp).length > 0) payload.stage2_hyperparams = s2Hp;
          }
          setRerunningId(rerunTask.id);
          rerunMutation.mutate({ id: rerunTask.id, data: payload });
        }}
        onCancel={() => { setRerunTask(null); rerunForm.resetFields(); }}
        confirmLoading={rerunMutation.isPending}
        width={640}
        destroyOnHidden
      >
        <Alert
          message={`原任务: ${rerunTask?.name || ''}${rerunTask?.train_mode === 'walk_forward' ? ' (Walk-Forward)' : ''}`}
          description={rerunTask?.train_mode === 'walk_forward'
            ? "Walk-Forward 任务将使用原始窗口配置重新训练，仅可修改时间区间和超参数"
            : "修改参数后重新执行训练，不修改则使用原参数"}
          type="info"
          showIcon
          style={{ marginBottom: 16 }}
        />
        <Form form={rerunForm} layout="vertical">
          {rerunTask?.model_type !== 'tsgru_lgb' ? (
            <>
              <Row gutter={16}>
                <Col span={8}>
                  <Form.Item name="model_type" label="模型类型" rules={[{ required: true }]}>
                    <Select options={[
                      { label: 'LightGBM', value: 'lightgbm' },
                      { label: 'XGBoost', value: 'xgboost' },
                      { label: 'CatBoost', value: 'catboost' },
                      { label: 'MLP', value: 'mlp' },
                      { label: 'LSTM', value: 'lstm' },
                      { label: 'GRU', value: 'gru' },
                      { label: 'TSGRU', value: 'tsgru' },
                      { label: 'Transformer', value: 'transformer' },
                      { label: 'ALSTM', value: 'alstm' },
                      { label: 'Localformer', value: 'localformer' },
                      { label: 'TRA', value: 'tra' },
                    ]} />
                  </Form.Item>
                </Col>
                <Col span={8}>
                  <Form.Item name="dataset" label="数据集" rules={[{ required: true }]}>
                    <Select options={[
                      { label: 'Alpha158', value: 'Alpha158' },
                      { label: 'Alpha360', value: 'Alpha360' },
                    ]} />
                  </Form.Item>
                </Col>
                <Col span={8}>
                  <Form.Item name="market" label="市场" rules={[{ required: true }]}>
                    <Select options={[
                      { label: '沪深300', value: 'csi300' },
                      { label: '中证500', value: 'csi500' },
                      { label: '中证1000', value: 'csi1000' },
                    ]} />
                  </Form.Item>
                </Col>
              </Row>
              <Form.Item noStyle shouldUpdate={(prev, cur) => prev.walk_forward !== cur.walk_forward}>
                {({ getFieldValue: gfv }) => gfv('walk_forward') ? (
                  <>
                    <Alert
                      message="Walk-Forward 滚动窗口验证"
                      description="系统将自动生成多组 训练/验证/测试 时间窗口，逐一训练并汇总指标"
                      type="info" showIcon style={{ marginBottom: 16 }}
                    />
                    <Form.Item name="total_range" label="总时间范围" rules={[{ required: true }]}>
                      <RangePicker
                        style={{ width: '100%' }}
                        disabledDate={(c) => c && c.isAfter(lastTradeDate, 'day')}
                        presets={[
                          { label: '近5年', value: [lastTradeDate.subtract(5, 'year'), lastTradeDate] },
                          { label: '近8年', value: [lastTradeDate.subtract(8, 'year'), lastTradeDate] },
                          { label: '近10年', value: [lastTradeDate.subtract(10, 'year'), lastTradeDate] },
                        ]}
                      />
                    </Form.Item>
                    <Row gutter={16}>
                      <Col span={6}><Form.Item name="train_months" label="训练窗口(月)" rules={[{ required: true }]}><InputNumber style={{ width: '100%' }} min={12} max={120} /></Form.Item></Col>
                      <Col span={6}><Form.Item name="valid_months" label="验证窗口(月)" rules={[{ required: true }]}><InputNumber style={{ width: '100%' }} min={1} max={24} /></Form.Item></Col>
                      <Col span={6}><Form.Item name="test_months" label="测试窗口(月)" rules={[{ required: true }]}><InputNumber style={{ width: '100%' }} min={1} max={24} /></Form.Item></Col>
                      <Col span={6}><Form.Item name="step_months" label="滚动步长(月)" rules={[{ required: true }]}><InputNumber style={{ width: '100%' }} min={1} max={24} /></Form.Item></Col>
                    </Row>
                  </>
                ) : (
                  <>
                    <Form.Item name="train_range" label="训练区间" rules={[{ required: true }]}>
                      <RangePicker style={{ width: '100%' }} disabledDate={(c) => c && c.isAfter(lastTradeDate, 'day')} />
                    </Form.Item>
                    <Form.Item name="valid_range" label="验证区间" rules={[{ required: true }]}>
                      <RangePicker style={{ width: '100%' }} disabledDate={(c) => c && c.isAfter(lastTradeDate, 'day')} />
                    </Form.Item>
                    <Form.Item name="test_range" label="测试区间" rules={[{ required: true }]}>
                      <RangePicker style={{ width: '100%' }} disabledDate={(c) => c && c.isAfter(lastTradeDate, 'day')} />
                    </Form.Item>
                  </>
                )}
              </Form.Item>
              <Collapse ghost items={[
                {
                  key: 'train_params',
                  label: <span style={{ fontWeight: 500 }}>训练参数</span>,
                  children: (
                    <Form.Item noStyle shouldUpdate={(prev, cur) => prev.model_type !== cur.model_type || prev.auto_tune !== cur.auto_tune}>
                      {({ getFieldValue }) => {
                        const mt = getFieldValue('model_type');
                        const autoTune = getFieldValue('auto_tune');
                        const isTree = ['lightgbm', 'xgboost', 'catboost'].includes(mt);
                        if (autoTune) {
                          return <Alert message="已启用自动调参，超参数将由 Optuna 自动搜索，无需手动设置" type="warning" showIcon />;
                        }
                        return isTree ? (
                          <Row gutter={16}>
                            <Col span={8}><Form.Item name="hp_learning_rate" label="learning_rate"><InputNumber style={{ width: '100%' }} step={0.001} placeholder="0.05" /></Form.Item></Col>
                            <Col span={8}><Form.Item name="hp_num_boost_round" label="num_boost_round"><InputNumber style={{ width: '100%' }} placeholder="1000" /></Form.Item></Col>
                            <Col span={8}><Form.Item name="hp_early_stopping_rounds" label="early_stopping_rounds"><InputNumber style={{ width: '100%' }} placeholder="50" /></Form.Item></Col>
                          </Row>
                        ) : (
                          <Row gutter={16}>
                            <Col span={6}><Form.Item name="hp_n_epochs" label="n_epochs"><InputNumber style={{ width: '100%' }} placeholder="100" /></Form.Item></Col>
                            <Col span={6}><Form.Item name="hp_lr" label="learning_rate"><InputNumber style={{ width: '100%' }} step={0.0001} placeholder="0.001" /></Form.Item></Col>
                            <Col span={6}><Form.Item name="hp_batch_size" label="batch_size"><InputNumber style={{ width: '100%' }} placeholder="2048" /></Form.Item></Col>
                            <Col span={6}><Form.Item name="hp_early_stop" label="early_stop"><InputNumber style={{ width: '100%' }} placeholder="10" /></Form.Item></Col>
                          </Row>
                        );
                      }}
                    </Form.Item>
                  ),
                },
                {
                  key: 'advanced',
                  label: <span style={{ fontWeight: 500 }}>高级选项</span>,
                  children: (
                    <>
                      <Row gutter={16} align="middle">
                        <Col span={8}>
                          <Form.Item name="auto_tune" label="自动调参 (Optuna)" valuePropName="checked">
                            <Checkbox>启用</Checkbox>
                          </Form.Item>
                        </Col>
                        <Col span={8}>
                          <Form.Item noStyle shouldUpdate={(prev, cur) => prev.auto_tune !== cur.auto_tune}>
                            {({ getFieldValue }) => getFieldValue('auto_tune') && (
                              <Form.Item name="tune_trials" label="搜索次数">
                                <InputNumber style={{ width: '100%' }} min={10} max={200} placeholder="30" />
                              </Form.Item>
                            )}
                          </Form.Item>
                        </Col>
                      </Row>
                      <Form.Item name="walk_forward" valuePropName="checked" style={{ marginBottom: 8 }}>
                        <Checkbox onChange={() => setWfPreview([])}>Walk-Forward 滚动窗口验证</Checkbox>
                      </Form.Item>
                    </>
                  ),
                },
              ]} />
            </>
          ) : (
            <>
              <Row gutter={16}>
                <Col span={8}>
                  <Form.Item label="组合类型">
                    <Select disabled value="tsgru_lgb" options={[{ label: 'TSGRU + LightGBM', value: 'tsgru_lgb' }]} />
                  </Form.Item>
                </Col>
                <Col span={16}>
                  <Form.Item name="market" label="市场" rules={[{ required: true }]}>
                    <Select options={[
                      { label: '沪深300', value: 'csi300' },
                      { label: '中证500', value: 'csi500' },
                      { label: '中证1000', value: 'csi1000' },
                    ]} />
                  </Form.Item>
                </Col>
              </Row>
              <Form.Item name="traditional_factors" label="传统因子" rules={[{ required: true }]}>
                <Checkbox.Group options={FACTOR_OPTIONS} />
              </Form.Item>
              <Form.Item name="train_range" label="训练区间" rules={[{ required: true }]}>
                <RangePicker style={{ width: '100%' }} disabledDate={(c) => c && c.isAfter(lastTradeDate, 'day')} />
              </Form.Item>
              <Form.Item name="valid_range" label="验证区间" rules={[{ required: true }]}>
                <RangePicker style={{ width: '100%' }} disabledDate={(c) => c && c.isAfter(lastTradeDate, 'day')} />
              </Form.Item>
              <Form.Item name="test_range" label="测试区间" rules={[{ required: true }]}>
                <RangePicker style={{ width: '100%' }} disabledDate={(c) => c && c.isAfter(lastTradeDate, 'day')} />
              </Form.Item>
              <Collapse
                ghost
                items={[
                  {
                    key: 'stage1',
                    label: <span style={{ fontWeight: 500 }}>Stage1 超参数 (TSGRU)</span>,
                    children: (
                      <Row gutter={16}>
                        <Col span={8}>
                          <Form.Item name="s1_hidden_size" label="hidden_size">
                            <InputNumber style={{ width: '100%' }} placeholder="64" />
                          </Form.Item>
                        </Col>
                        <Col span={8}>
                          <Form.Item name="s1_n_epochs" label="n_epochs">
                            <InputNumber style={{ width: '100%' }} placeholder="100" />
                          </Form.Item>
                        </Col>
                        <Col span={8}>
                          <Form.Item name="s1_lr" label="learning_rate">
                            <InputNumber style={{ width: '100%' }} step={0.0001} placeholder="0.001" />
                          </Form.Item>
                        </Col>
                        <Col span={24}>
                          <Form.Item name="s1_scales" label="scales (时间尺度)">
                            <Input placeholder="1,5,20" />
                          </Form.Item>
                        </Col>
                      </Row>
                    ),
                  },
                  {
                    key: 'stage2',
                    label: <span style={{ fontWeight: 500 }}>Stage2 超参数 (LightGBM)</span>,
                    children: (
                      <Row gutter={16}>
                        <Col span={8}>
                          <Form.Item name="s2_num_leaves" label="num_leaves">
                            <InputNumber style={{ width: '100%' }} placeholder="210" />
                          </Form.Item>
                        </Col>
                        <Col span={8}>
                          <Form.Item name="s2_learning_rate" label="learning_rate">
                            <InputNumber style={{ width: '100%' }} step={0.001} placeholder="0.0421" />
                          </Form.Item>
                        </Col>
                        <Col span={8}>
                          <Form.Item name="s2_num_boost_round" label="num_boost_round">
                            <InputNumber style={{ width: '100%' }} placeholder="1000" />
                          </Form.Item>
                        </Col>
                      </Row>
                    ),
                  },
                ]}
              />
            </>
          )}
        </Form>
      </Modal>}

      <Drawer
        title={null}
        open={!!selectedTaskId}
        onClose={() => setSelectedTaskId(null)}
        width={680}
        destroyOnHidden
      >
        {renderDrawerContent()}
      </Drawer>
    </div>
  );
}
