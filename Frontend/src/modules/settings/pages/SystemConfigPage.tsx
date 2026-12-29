import { deviceLabel } from '../../../utils/display';
import { formatAiModelLabel } from '../../../utils/aiModel';
import { Alert, Button, Descriptions, Tag } from 'antd';
import { useGetServerHealthQuery } from '../../../stores/baseApi';

export default function SystemConfigPage() {
    const { data, error, isFetching, refetch } = useGetServerHealthQuery(undefined, { pollingInterval: 15000 });
    const ready = !error && data?.status === 'healthy';
    const info = data?.model_info;
    const thresholdSourceText: Record<string, string> = {
        checkpoint: 'Tích hợp sẵn trong checkpoint',
        file: 'Từ tệp optimal_thresholds.npy',
        default: 'Mặc định 0,5',
    };
    return (
        <div className="page-shell max-w-4xl mx-auto space-y-5 text-on-surface dark:text-white">
            <div className="flex justify-between gap-3 items-center">
                <h2 className="text-2xl font-semibold">Trạng thái hệ thống AI</h2>
                <Button onClick={() => refetch()} loading={isFetching}>Kiểm tra lại</Button>
            </div>
            {error ? <Alert type="error" showIcon title="Không kết nối được dịch vụ AI" description="Kiểm tra kết nối hệ thống và thử lại." /> :
                <Tag color={ready ? 'green' : 'orange'}>{ready ? 'Sẵn sàng phân tích' : 'Đang chờ mô hình và bộ xác thực'}</Tag>}
            {data && <Descriptions bordered column={1} size="small">
                <Descriptions.Item label="Thời điểm kiểm tra">{new Date(data.checkedAt).toLocaleString('vi-VN')}</Descriptions.Item>
                <Descriptions.Item label="Mô hình phân tích">{data.modelLoaded ? 'Đã nạp' : 'Chưa nạp'} · {formatAiModelLabel(data.modelVersion)}{data.model_file ? ` (${data.model_file})` : ''}</Descriptions.Item>
                {info && <Descriptions.Item label="Cấu hình kiến trúc">
                    {`${String(info.model_size || 'large').toUpperCase()} · ${info.img_size || 384}×${info.img_size || 384} px · SwinV2 ${Array.isArray(info.swin_window) ? info.swin_window.join('×') : '12×12'} · CBIR ${info.embedding_dim || '—'}D`}
                </Descriptions.Item>}
                {info && <Descriptions.Item label="Chỉ số & an toàn nạp trọng số">
                    {`${info.epoch != null ? `Epoch ${info.epoch}` : 'Checkpoint'}${info.best_auroc != null ? ` · Val AUROC ${Number(info.best_auroc).toFixed(4)}` : ''} · weights_only=${info.weights_only ? 'True' : 'False'}${info.strict_matched ? ' · Khớp khóa 100%' : ''}`}
                </Descriptions.Item>}
                {info?.threshold_source && <Descriptions.Item label="Nguồn ngưỡng phân loại">
                    {thresholdSourceText[info.threshold_source] || info.threshold_source}
                </Descriptions.Item>}
                <Descriptions.Item label="Thiết bị">{deviceLabel(data.device)}</Descriptions.Item>
                <Descriptions.Item label="Bộ định vị bổ sung (YOLO)">{data.yolo_loaded ? 'Đã nạp (YOLO11m)' : 'Chưa nạp trọng số'}</Descriptions.Item>
                <Descriptions.Item label="Kho ca tham chiếu (CBIR)">
                    {data.cbir?.available ? `Sẵn sàng · ${data.cbir.count ?? 0} ca · ${data.cbir.embeddingDim ?? info?.embedding_dim ?? '—'} chiều` : 'Chưa sẵn sàng'}
                </Descriptions.Item>
                <Descriptions.Item label="Bộ xác thực X-quang">{data.imageValidation?.enabled ? data.imageValidation.loaded ? 'Sẵn sàng' : 'Chưa sẵn sàng' : 'Đang tắt'}</Descriptions.Item>
                <Descriptions.Item label="Suy luận đang chạy">{data.inference?.active ?? 'Chưa ghi nhận'}</Descriptions.Item>
                <Descriptions.Item label="Yêu cầu đang chờ">{data.inference?.waiting ?? 'Chưa ghi nhận'}</Descriptions.Item>
                <Descriptions.Item label="Thời gian phản hồi">{data.latencyMs} ms</Descriptions.Item>
            </Descriptions>}
        </div>
    );
}
