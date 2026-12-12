import 'dotenv/config';
import express from 'express';
import type { Request, Response, NextFunction } from 'express';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import multer from 'multer';
import { GoogleGenAI, Type } from '@google/genai';
import mammoth from 'mammoth';
import type {
  DailyEvaluationRating,
  Exam,
  ExamAccessMode,
  ExamAttempt,
  ExamQuestion,
  ExamStartSession,
  QuestionErrorReport,
  QuestionSubmissionPayload,
  QuestionType,
  TrueFalseSubItem,
} from './src/types/app.ts';
import {
  generateAnalyticsPdfBuffer,
  normalizeAnalyticsTimeRange,
} from './src/utils/analyticsPdfReport.ts';
import {
  getQuestionMaxPoints,
  getQuestionType,
  gradeExamSubmission,
  parseExamQuestionsFromText,
  recalculateAttemptAfterManualGrade,
  sanitizeImageUrl,
} from './src/utils/examGrading.ts';

const PORT = Number(process.env.PORT) || 3000;
const isProduction = process.env.NODE_ENV === 'production';

const DATA_DIR = process.env.FOLIONOTE_DATA_DIR
  ? path.resolve(process.env.FOLIONOTE_DATA_DIR)
  : path.resolve(process.cwd(), 'data');
const LIBRARY_DIR = path.join(DATA_DIR, 'library');
const NOTEBOOK_DIR = path.join(DATA_DIR, 'notebook');
const IMAGES_DIR = path.join(DATA_DIR, 'images');
const STORE_PATH = path.join(DATA_DIR, 'store.json');

type ExamRecord = Exam;

interface LibraryDocumentRecord {
  id: string;
  fileName: string;
  folderPath: string;
  relativePath: string;
  category: 'pdf' | 'doc' | 'other';
  extension: string;
  mimeType: string;
  sizeBytes: number;
  storedFileName: string;
  uploadedAt: string;
  examYear?: string;
  isSample?: boolean;
}

interface CustomLibraryFolderRecord {
  id: string;
  folderPath: string;
  group?: string;
  subGroup?: string;
  description?: string;
  createdAt: string;
}

interface FolderExamLinkRecord {
  examId: string;
  examYear?: string;
}

type NotebookGroupId =
  | 'grades'
  | 'chuyen_cap2'
  | 'chuyen_cap3'
  | 'university'
  | 'olympiad_uni'
  | 'masters';

interface NotebookDocRecord {
  id: string;
  topicId: string;
  sectionId: string;
  group: NotebookGroupId;
  title: string;
  fileName: string;
  fileType: 'pdf' | 'doc';
  extension: string;
  mimeType: string;
  sizeBytes: number;
  summary: string;
  keyPoints: string[];
  storedFileName: string;
  createdAt: string;
}

interface NotebookTopicRecord {
  id: string;
  subjectId: string;
  sectionId: string;
  group: NotebookGroupId;
  title: string;
  levelLabel: string;
  courseName?: string;
  summary: string;
  keyPoints: string[];
  createdAt: string;
}

interface AdminCredentialRecord {
  salt: string;
  hash: string;
  createdAt: string;
}

interface StudentDailyEvaluationRecord {
  id: string;
  date: string;
  rating: DailyEvaluationRating;
  note: string;
  createdAt: string;
  updatedAt?: string;
}

interface StudentAccountRecord {
  id: string;
  username: string;
  fullName: string;
  className: string;
  passwordSalt: string;
  passwordHash: string;
  isActive: boolean;
  notes: string;
  createdAt: string;
  lastLoginAt?: string;
  evaluations: StudentDailyEvaluationRecord[];
}

interface ExamSessionRecord {
  sessionId: string;
  examId: string;
  userKey: string;
  startedAtMs: number;
  expiresAtMs: number;
  durationMinutes: number;
}

interface StoreData {
  exams: ExamRecord[];
  documents: LibraryDocumentRecord[];
  customFolders: CustomLibraryFolderRecord[];
  libraryExamLinks: Record<string, FolderExamLinkRecord[]>;
  notebookDocs: NotebookDocRecord[];
  notebookTopics: NotebookTopicRecord[];
  notebookExamLinks: Record<string, string[]>;
  studentAccounts: StudentAccountRecord[];
  examSessions?: Record<string, ExamSessionRecord>;
  questionReports?: QuestionErrorReport[];
  adminCredential?: AdminCredentialRecord;
}

const PDF_EXTENSIONS = new Set(['.pdf']);
const DOC_EXTENSIONS = new Set(['.doc', '.docx', '.odt', '.rtf', '.txt', '.md']);
const OTHER_EXTENSIONS = new Set(['.ppt', '.pptx', '.xls', '.xlsx', '.csv']);

const MIME_BY_EXT: Record<string, string> = {
  '.pdf': 'application/pdf',
  '.doc': 'application/msword',
  '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
  '.txt': 'text/plain; charset=utf-8',
  '.md': 'text/markdown; charset=utf-8',
  '.rtf': 'application/rtf',
  '.odt': 'application/vnd.oasis.opendocument.text',
  '.ppt': 'application/vnd.ms-powerpoint',
  '.pptx': 'application/vnd.openxmlformats-officedocument.presentationml.presentation',
  '.xls': 'application/vnd.ms-excel',
  '.xlsx': 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
  '.csv': 'text/csv; charset=utf-8',
};

function getExt(fileName: string): string {
  const idx = fileName.lastIndexOf('.');
  return idx >= 0 ? fileName.slice(idx).toLowerCase() : '';
}

function isSupportedDocExt(ext: string): boolean {
  return PDF_EXTENSIONS.has(ext) || DOC_EXTENSIONS.has(ext) || OTHER_EXTENSIONS.has(ext);
}

function classifyExt(ext: string): 'pdf' | 'doc' | 'other' {
  if (PDF_EXTENSIONS.has(ext)) return 'pdf';
  if (DOC_EXTENSIONS.has(ext)) return 'doc';
  return 'other';
}

function parseFolderPath(relativePath: string): string {
  const clean = relativePath.replace(/\\/g, '/').trim();
  const parts = clean.split('/').filter(Boolean);
  if (parts.length <= 1) return 'Thư mục chung';
  return parts.slice(0, -1).join('/');
}

function wrapPdfTextLines(lines: string[], maxLen = 78): string[] {
  const result: string[] = [];
  for (const raw of lines) {
    const clean = raw
      .normalize('NFD')
      .replace(/[\u0300-\u036f]/g, '')
      .replace(/đ/g, 'd')
      .replace(/Đ/g, 'D')
      .replace(/[()\\]/g, '')
      .trim();
    if (!clean) continue;
    const words = clean.split(/\s+/);
    let current = '';
    for (const w of words) {
      if ((current + ' ' + w).trim().length > maxLen && current) {
        result.push(current);
        current = w;
      } else {
        current = (current + ' ' + w).trim();
      }
    }
    if (current) result.push(current);
  }
  return result.slice(0, 34);
}

function createMinimalValidPdf(title: string, bodyLines: string[]): Buffer {
  const safeText = (txt: string) =>
    txt
      .normalize('NFD')
      .replace(/[\u0300-\u036f]/g, '')
      .replace(/đ/g, 'd')
      .replace(/Đ/g, 'D')
      .replace(/[()\\]/g, '');

  const wrappedTitle = wrapPdfTextLines([title], 54);
  const wrappedBody = wrapPdfTextLines(bodyLines, 78);

  const streamOps = [
    'BT',
    '/F1 15 Tf',
    '50 780 Td',
    ...wrappedTitle.map((line, idx) =>
      idx === 0 ? `(${safeText(line)}) Tj` : `0 -20 Td (${safeText(line)}) Tj`,
    ),
    '/F1 11 Tf',
    ...wrappedBody.map((line, idx) => `0 ${idx === 0 ? -28 : -17} Td (${safeText(line)}) Tj`),
    'ET',
  ].join('\n');

  const objects: string[] = [
    '1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj',
    '2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj',
    '3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj',
    `4 0 obj << /Length ${Buffer.byteLength(streamOps, 'utf8')} >> stream\n${streamOps}\nendstream endobj`,
    '5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj',
  ];

  let pdf = '%PDF-1.4\n';
  const offsets: number[] = [0];
  for (const obj of objects) {
    offsets.push(Buffer.byteLength(pdf, 'utf8'));
    pdf += `${obj}\n`;
  }
  const xrefPos = Buffer.byteLength(pdf, 'utf8');
  pdf += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`;
  for (let i = 1; i < offsets.length; i++) {
    pdf += `${String(offsets[i]).padStart(10, '0')} 00000 n \n`;
  }
  pdf += `trailer << /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xrefPos}\n%%EOF\n`;
  return Buffer.from(pdf, 'utf8');
}

function ensureStoreInitialized(): StoreData {
  fs.mkdirSync(LIBRARY_DIR, { recursive: true });
  fs.mkdirSync(NOTEBOOK_DIR, { recursive: true });
  fs.mkdirSync(IMAGES_DIR, { recursive: true });
  if (fs.existsSync(STORE_PATH)) {
    try {
      const parsed = JSON.parse(fs.readFileSync(STORE_PATH, 'utf8')) as Partial<StoreData>;
      if (Array.isArray(parsed.exams) && Array.isArray(parsed.documents)) {
        const rawDocs = Array.isArray(parsed.notebookDocs) ? parsed.notebookDocs : [];
        const normalizedDocs: NotebookDocRecord[] = rawDocs.map((d) => {
          const legacy = d as unknown as Record<string, unknown>;
          const fileName = typeof d.fileName === 'string' && d.fileName ? d.fileName : 'tai-lieu.pdf';
          const ext = typeof d.extension === 'string' && d.extension ? d.extension : getExt(fileName) || '.pdf';
          return {
            id: d.id,
            topicId: typeof d.topicId === 'string' && d.topicId ? d.topicId : d.sectionId || 'custom',
            sectionId: d.sectionId || 'lop-1',
            group: (d.group || 'grades') as NotebookGroupId,
            title: d.title || fileName,
            fileName,
            fileType: d.fileType || (ext === '.pdf' ? 'pdf' : 'doc'),
            extension: ext,
            mimeType: d.mimeType || MIME_BY_EXT[ext] || 'application/pdf',
            sizeBytes: Number(d.sizeBytes) || 0,
            summary:
              d.summary ||
              (typeof legacy.description === 'string' ? legacy.description : 'Tài liệu tải lên.'),
            keyPoints: Array.isArray(d.keyPoints)
              ? d.keyPoints
              : Array.isArray(legacy.topics)
                ? (legacy.topics as string[])
                : [],
            storedFileName: d.storedFileName,
            createdAt: d.createdAt || new Date().toISOString(),
          };
        });
        return {
          exams: parsed.exams,
          documents: parsed.documents,
          customFolders: Array.isArray(parsed.customFolders) ? parsed.customFolders : [],
          libraryExamLinks:
            parsed.libraryExamLinks && typeof parsed.libraryExamLinks === 'object'
              ? parsed.libraryExamLinks
              : {},
          notebookDocs: normalizedDocs,
          notebookTopics: Array.isArray(parsed.notebookTopics) ? parsed.notebookTopics : [],
          notebookExamLinks:
            parsed.notebookExamLinks && typeof parsed.notebookExamLinks === 'object'
              ? parsed.notebookExamLinks
              : {},
          studentAccounts: Array.isArray(parsed.studentAccounts) ? parsed.studentAccounts : [],
          examSessions:
            parsed.examSessions && typeof parsed.examSessions === 'object'
              ? parsed.examSessions
              : {},
          questionReports: Array.isArray(parsed.questionReports) ? parsed.questionReports : [],
          ...(parsed.adminCredential &&
          typeof parsed.adminCredential.salt === 'string' &&
          typeof parsed.adminCredential.hash === 'string'
            ? { adminCredential: parsed.adminCredential }
            : {}),
        };
      }
    } catch {
      // Rebuild seed if corrupted
    }
  }

  const samplePdfName = 'sample-raft-de-cuong.pdf';
  const samplePdfBuffer = createMinimalValidPdf('De cuong On tap He phan tan - Thuat toan Raft', [
    '1. Muc tieu: Dam bao cac may trang thai sao chep dong nhat du lieu.',
    '2. Bau chon Leader: Nhiem ky tang don dieu va bo dem ngau nhien 150-300ms.',
    '3. Sao chep Log: Su dung AppendEntries voi prevLogIndex va prevLogTerm.',
    '4. Quorum: Can it nhat N/2 + 1 phieu de xac nhan ghi moi an toan.',
  ]);
  fs.writeFileSync(path.join(LIBRARY_DIR, samplePdfName), samplePdfBuffer);

  const sampleTxtName = 'sample-ghi-chu-cau-truc-du-lieu.txt';
  fs.writeFileSync(
    path.join(LIBRARY_DIR, sampleTxtName),
    [
      'Tài liệu ôn tập Cấu trúc dữ liệu & Giải thuật',
      '----------------------------------------------',
      '- Ngăn xếp (Stack): LIFO - vào sau ra trước, ứng dụng duyệt DFS và khử đệ quy.',
      '- Hàng đợi (Queue): FIFO - vào trước ra trước, ứng dụng duyệt BFS.',
      '- Cây tìm kiếm nhị phân (BST): Tìm kiếm trung bình O(log n), trường hợp xấu nhất O(n).',
      '- Bảng băm (Hash Table): Truy cập trung bình O(1) nếu hàm băm phân bố đều.',
    ].join('\n'),
    'utf8',
  );

  const initialStore: StoreData = {
    exams: [
      {
        id: 'exam-sample-raft',
        title: 'Đề kiểm tra Hệ phân tán & Thuật toán Raft',
        subject: 'Hệ phân tán',
        description:
          'Đề trắc nghiệm 5 câu kiểm tra kiến thức về bầu chọn Leader, sao chép Log và quy tắc Quorum trong cụm phân tán.',
        authorName: 'Nhóm Học thuật',
        durationMinutes: 10,
        createdAt: '2026-12-08T08:00:00.000Z',
        isSample: true,
        questions: [
          {
            id: 'q-1',
            prompt: 'Trong một cụm Raft gồm 5 máy chủ, ứng cử viên cần tối thiểu bao nhiêu phiếu để trở thành Leader?',
            options: [
              { id: 'o-1', label: 'A', text: '2 phiếu' },
              { id: 'o-2', label: 'B', text: '3 phiếu' },
              { id: 'o-3', label: 'C', text: '4 phiếu' },
              { id: 'o-4', label: 'D', text: '5 phiếu' },
            ],
            correctOptionId: 'o-2',
            explanation: 'Raft yêu cầu đa số tuyệt đối (N/2 + 1). Với N = 5, quorum tối thiểu là 3 phiếu.',
          },
          {
            id: 'q-2',
            prompt: 'Cơ chế nào giúp Raft hạn chế tình trạng chia phiếu kéo dài khi bầu chọn Leader?',
            options: [
              { id: 'o-1', label: 'A', text: 'Chọn nút có địa chỉ IP nhỏ nhất' },
              { id: 'o-2', label: 'B', text: 'Dùng thời gian chờ bầu chọn ngẫu nhiên (150ms–300ms)' },
              { id: 'o-3', label: 'C', text: 'Tạm dừng toàn bộ cụm trong 10 giây' },
              { id: 'o-4', label: 'D', text: 'Cho phép nhiều Leader cùng hoạt động song song' },
            ],
            correctOptionId: 'o-2',
            explanation: 'Thời gian chờ ngẫu nhiên giúp một ứng cử viên hết giờ trước và thu thập đủ phiếu trước các nút khác.',
          },
          {
            id: 'q-3',
            prompt: 'Hai trường nào trong AppendEntries RPC dùng để kiểm tra tính khớp của nhật ký (Log Matching)?',
            options: [
              { id: 'o-1', label: 'A', text: 'prevLogIndex và prevLogTerm' },
              { id: 'o-2', label: 'B', text: 'leaderId và commitIndex' },
              { id: 'o-3', label: 'C', text: 'nodePort và heartbeatMs' },
              { id: 'o-4', label: 'D', text: 'clientId và sequenceNum' },
            ],
            correctOptionId: 'o-1',
            explanation: 'Follower kiểm tra prevLogIndex và prevLogTerm để phát hiện sai lệch ngay lập tức.',
          },
          {
            id: 'q-4',
            prompt: 'Điều gì xảy ra nếu một Leader cũ bị cô lập ở phân vùng thiểu số kết nối lại với cụm chính?',
            options: [
              { id: 'o-1', label: 'A', text: 'Nó ghi đè toàn bộ log của Leader mới' },
              { id: 'o-2', label: 'B', text: 'Nó phát hiện nhiệm kỳ cao hơn và lập tức chuyển về Follower' },
              { id: 'o-3', label: 'C', text: 'Nó tự động khởi động lại cả cụm' },
              { id: 'o-4', label: 'D', text: 'Cụm giữ cả hai Leader vĩnh viễn' },
            ],
            correctOptionId: 'o-2',
            explanation: 'Bất kỳ nút nào nhận thông điệp có term lớn hơn đều lập tức hạ cấp về trạng thái Follower.',
          },
          {
            id: 'q-5',
            prompt: 'Khi nào một mục log mới được xem là đã commit an toàn?',
            options: [
              { id: 'o-1', label: 'A', text: 'Ngay khi Leader ghi vào RAM cục bộ' },
              { id: 'o-2', label: 'B', text: 'Khi toàn bộ 100% máy chủ trong cụm xác nhận' },
              { id: 'o-3', label: 'C', text: 'Khi Leader đã sao chép mục thuộc term hiện tại lên đa số máy chủ' },
              { id: 'o-4', label: 'D', text: 'Sau khi hết nhiệm kỳ hiện tại' },
            ],
            correctOptionId: 'o-3',
            explanation: 'Chỉ cần đa số (quorum) lưu thành công mục thuộc term hiện tại, mục đó được coi là committed.',
          },
        ],
        attempts: [],
      },
      {
        id: 'exam-sample-dsa',
        title: 'Đề ôn tập Cấu trúc dữ liệu & Giải thuật',
        subject: 'Cấu trúc dữ liệu',
        description:
          'Bài trắc nghiệm ngắn 4 câu ôn tập độ phức tạp thuật toán, ngăn xếp, hàng đợi và cây tìm kiếm.',
        authorName: 'Câu lạc bộ Thuật toán',
        durationMinutes: 8,
        createdAt: '2026-12-08T07:30:00.000Z',
        isSample: true,
        questions: [
          {
            id: 'q-1',
            prompt: 'Cấu trúc dữ liệu nào hoạt động theo nguyên tắc FIFO (Vào trước – Ra trước)?',
            options: [
              { id: 'o-1', label: 'A', text: 'Ngăn xếp (Stack)' },
              { id: 'o-2', label: 'B', text: 'Hàng đợi (Queue)' },
              { id: 'o-3', label: 'C', text: 'Cây nhị phân' },
              { id: 'o-4', label: 'D', text: 'Đống cực đại (Max Heap)' },
            ],
            correctOptionId: 'o-2',
            explanation: 'Queue xử lý phần tử được thêm vào sớm nhất trước tiên (First-In, First-Out).',
          },
          {
            id: 'q-2',
            prompt: 'Độ phức tạp tìm kiếm nhị phân (Binary Search) trên mảng đã sắp xếp có N phần tử là bao nhiêu?',
            options: [
              { id: 'o-1', label: 'A', text: 'O(1)' },
              { id: 'o-2', label: 'B', text: 'O(log N)' },
              { id: 'o-3', label: 'C', text: 'O(N)' },
              { id: 'o-4', label: 'D', text: 'O(N log N)' },
            ],
            correctOptionId: 'o-2',
            explanation: 'Mỗi bước tìm kiếm nhị phân loại bỏ một nửa không gian tìm kiếm, cho độ phức tạp O(log N).',
          },
          {
            id: 'q-3',
            prompt: 'Thuật toán duyệt đồ thị theo chiều rộng (BFS) thường sử dụng cấu trúc dữ liệu nào?',
            options: [
              { id: 'o-1', label: 'A', text: 'Hàng đợi (Queue)' },
              { id: 'o-2', label: 'B', text: 'Ngăn xếp (Stack)' },
              { id: 'o-3', label: 'C', text: 'Danh sách liên kết vòng' },
              { id: 'o-4', label: 'D', text: 'Cây AVL' },
            ],
            correctOptionId: 'o-1',
            explanation: 'BFS thăm các đỉnh theo từng lớp khoảng cách tăng dần nên sử dụng Queue.',
          },
          {
            id: 'q-4',
            prompt: 'Trong trường hợp xấu nhất khi cây tìm kiếm nhị phân (BST) bị lệch hoàn toàn, độ phức tạp tìm kiếm là?',
            options: [
              { id: 'o-1', label: 'A', text: 'O(1)' },
              { id: 'o-2', label: 'B', text: 'O(log N)' },
              { id: 'o-3', label: 'C', text: 'O(N)' },
              { id: 'o-4', label: 'D', text: 'O(N^2)' },
            ],
            correctOptionId: 'o-3',
            explanation: 'Khi BST suy biến thành danh sách liên kết, chiều cao cây bằng N nên tìm kiếm mất O(N).',
          },
        ],
        attempts: [],
      },
    ],
    documents: [
      {
        id: 'doc-sample-raft-pdf',
        fileName: 'De_cuong_he_phan_tan_Raft.pdf',
        folderPath: 'Tai_lieu_mau/He_phan_tan',
        relativePath: 'Tai_lieu_mau/He_phan_tan/De_cuong_he_phan_tan_Raft.pdf',
        category: 'pdf',
        extension: '.pdf',
        mimeType: 'application/pdf',
        sizeBytes: samplePdfBuffer.byteLength,
        storedFileName: samplePdfName,
        uploadedAt: '2026-12-08T08:00:00.000Z',
        isSample: true,
      },
      {
        id: 'doc-sample-dsa-txt',
        fileName: 'Tom_tat_Cau_truc_du_lieu.txt',
        folderPath: 'Tai_lieu_mau/Cau_truc_du_lieu',
        relativePath: 'Tai_lieu_mau/Cau_truc_du_lieu/Tom_tat_Cau_truc_du_lieu.txt',
        category: 'doc',
        extension: '.txt',
        mimeType: 'text/plain; charset=utf-8',
        sizeBytes: fs.statSync(path.join(LIBRARY_DIR, sampleTxtName)).size,
        storedFileName: sampleTxtName,
        uploadedAt: '2026-12-08T07:45:00.000Z',
        isSample: true,
      },
    ],
    customFolders: [],
    libraryExamLinks: {},
    notebookDocs: [],
    notebookTopics: [],
    notebookExamLinks: {},
    studentAccounts: [],
    examSessions: {},
    questionReports: [],
  };

  fs.writeFileSync(STORE_PATH, JSON.stringify(initialStore, null, 2), 'utf8');
  return initialStore;
}

function saveStore(store: StoreData) {
  fs.mkdirSync(DATA_DIR, { recursive: true });
  fs.writeFileSync(STORE_PATH, JSON.stringify(store, null, 2), 'utf8');
}

function getGenAIClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey) {
    const err = new Error('Chưa cấu hình GEMINI_API_KEY trên máy chủ để trích xuất bằng AI.');
    (err as Error & { statusCode?: number }).statusCode = 500;
    throw err;
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

const uploadTemp = multer({
  dest: path.join(os.tmpdir(), 'folionote-uploads'),
  limits: {
    fileSize: 50 * 1024 * 1024, // 50 MB per file
    files: 60,
  },
});

const EXAM_EXTRACT_SCHEMA = {
  type: Type.OBJECT,
  properties: {
    title: { type: Type.STRING, description: 'Tiêu đề đề thi gợi ý bằng tiếng Việt.' },
    subject: { type: Type.STRING, description: 'Môn học hoặc chủ đề chính.' },
    questions: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          loai_cau_hoi: {
            type: Type.STRING,
            description: 'trac_nghiem | dung_sai | tra_loi_ngan | tu_luan',
          },
          prompt: { type: Type.STRING, description: 'Nội dung câu hỏi (giữ nguyên LaTeX $...$ nếu có).' },
          options: {
            type: Type.ARRAY,
            items: {
              type: Type.OBJECT,
              properties: {
                label: { type: Type.STRING, description: 'A, B, C hoặc D' },
                text: { type: Type.STRING, description: 'Nội dung lựa chọn.' },
              },
              required: ['label', 'text'],
            },
          },
          correctLabel: { type: Type.STRING, description: 'Chữ cái đáp án đúng (A, B, C hoặc D).' },
          trueFalseItems: {
            type: Type.ARRAY,
            items: {
              type: Type.OBJECT,
              properties: {
                label: { type: Type.STRING, description: 'a, b, c hoặc d' },
                text: { type: Type.STRING, description: 'Nội dung ý nhỏ' },
                isCorrect: { type: Type.BOOLEAN, description: 'true nếu Đúng, false nếu Sai' },
              },
              required: ['label', 'text', 'isCorrect'],
            },
          },
          shortAnswerCorrect: { type: Type.STRING, description: 'Đáp án chuẩn cho câu trả lời ngắn.' },
          explanation: { type: Type.STRING, description: 'Giải thích ngắn gọn đáp án đúng.' },
        },
        required: ['prompt'],
      },
    },
  },
  required: ['title', 'subject', 'questions'],
};

const SESSION_SECRET =
  process.env.SESSION_SECRET?.trim() || crypto.randomBytes(32).toString('hex');
const ADMIN_SESSION_TTL_MS = 12 * 60 * 60 * 1000;
const STUDENT_SESSION_TTL_MS = 24 * 60 * 60 * 1000;
const revokedTokenIds = new Set<string>();

const IMAGE_MIME_BY_EXT: Record<string, string> = {
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.gif': 'image/gif',
};

const IMAGE_EXT_BY_MIME: Record<string, string> = {
  'image/png': '.png',
  'image/jpeg': '.jpg',
  'image/jpg': '.jpg',
  'image/webp': '.webp',
  'image/gif': '.gif',
};

function getEnvAdminPasscode(): string {
  return process.env.ADMIN_PASSCODE?.trim() || '';
}

function hashPasswordScrypt(secret: string): { salt: string; hash: string } {
  const salt = crypto.randomBytes(16).toString('hex');
  const hash = crypto.scryptSync(secret, salt, 64).toString('hex');
  return { salt, hash };
}

function hashAdminPasscode(passcode: string): AdminCredentialRecord {
  const { salt, hash } = hashPasswordScrypt(passcode);
  return { salt, hash, createdAt: new Date().toISOString() };
}

function constantTimeStringEqual(a: string, b: string): boolean {
  const hashA = crypto.createHash('sha256').update(a).digest();
  const hashB = crypto.createHash('sha256').update(b).digest();
  return crypto.timingSafeEqual(hashA, hashB);
}

function verifyScryptSecret(secret: string, salt: string, hexHash: string): boolean {
  const derived = crypto.scryptSync(secret, salt, 64);
  const expected = Buffer.from(hexHash, 'hex');
  if (derived.length !== expected.length) return false;
  return crypto.timingSafeEqual(derived, expected);
}

function verifyStoredPasscode(passcode: string, cred: AdminCredentialRecord): boolean {
  return verifyScryptSecret(passcode, cred.salt, cred.hash);
}

function getAdminAuthMode(store: StoreData): 'env' | 'claimed' | 'unclaimed' {
  if (getEnvAdminPasscode()) return 'env';
  if (store.adminCredential?.hash && store.adminCredential?.salt) return 'claimed';
  return 'unclaimed';
}

function signSessionPayload(payload: Record<string, unknown>): string {
  const encoded = Buffer.from(JSON.stringify(payload), 'utf8').toString('base64url');
  const sig = crypto.createHmac('sha256', SESSION_SECRET).update(encoded).digest('base64url');
  return `${encoded}.${sig}`;
}

function issueAdminToken(): string {
  return signSessionPayload({
    jti: crypto.randomUUID(),
    role: 'admin',
    exp: Date.now() + ADMIN_SESSION_TTL_MS,
  });
}

function issueStudentToken(student: StudentAccountRecord): string {
  return signSessionPayload({
    jti: crypto.randomUUID(),
    role: 'student',
    sub: student.id,
    username: student.username,
    fullName: student.fullName,
    className: student.className,
    exp: Date.now() + STUDENT_SESSION_TTL_MS,
  });
}

function extractBearerToken(req: Request): string | null {
  const authHeader = req.headers.authorization;
  if (!authHeader || !authHeader.startsWith('Bearer ')) return null;
  const token = authHeader.slice('Bearer '.length).trim();
  return token || null;
}

interface VerifiedSession {
  jti: string;
  role: 'admin' | 'student';
  exp: number;
  sub?: string;
  username?: string;
  fullName?: string;
  className?: string;
}

function verifySessionToken(token: string | null, store?: StoreData): VerifiedSession | null {
  if (!token) return null;
  const dotIdx = token.indexOf('.');
  if (dotIdx <= 0) return null;
  const encoded = token.slice(0, dotIdx);
  const sig = token.slice(dotIdx + 1);
  if (!encoded || !sig) return null;

  const expectedSig = crypto
    .createHmac('sha256', SESSION_SECRET)
    .update(encoded)
    .digest('base64url');
  if (!constantTimeStringEqual(sig, expectedSig)) return null;

  try {
    const payload = JSON.parse(Buffer.from(encoded, 'base64url').toString('utf8')) as {
      jti?: string;
      role?: string;
      sub?: string;
      username?: string;
      fullName?: string;
      className?: string;
      exp?: number;
    };
    if (
      typeof payload.jti !== 'string' ||
      typeof payload.exp !== 'number' ||
      payload.exp <= Date.now() ||
      revokedTokenIds.has(payload.jti)
    ) {
      return null;
    }
    if (payload.role === 'admin') {
      return { jti: payload.jti, role: 'admin', exp: payload.exp };
    }
    if (payload.role === 'student' && typeof payload.sub === 'string') {
      const currentStore = store ?? ensureStoreInitialized();
      const account = currentStore.studentAccounts.find((s) => s.id === payload.sub);
      if (!account || !account.isActive) {
        return null;
      }
      return {
        jti: payload.jti,
        role: 'student',
        exp: payload.exp,
        sub: account.id,
        username: account.username,
        fullName: account.fullName,
        className: account.className,
      };
    }
    return null;
  } catch {
    return null;
  }
}

function verifyAdminToken(token: string | null): { jti: string; role: string; exp: number } | null {
  const session = verifySessionToken(token);
  if (!session || session.role !== 'admin') return null;
  return session;
}

function isAuthenticatedAdmin(req: Request): boolean {
  return verifyAdminToken(extractBearerToken(req)) !== null;
}

function requireAdmin(req: Request, res: Response, next: NextFunction): void {
  if (!isAuthenticatedAdmin(req)) {
    res.status(403).json({
      error: 'Chức năng này chỉ dành cho Quản trị viên (Admin). Vui lòng đăng nhập Admin để truy cập.',
    });
    return;
  }
  next();
}

function getAuthenticatedUserSession(req: Request, store?: StoreData): VerifiedSession | null {
  const session = verifySessionToken(extractBearerToken(req), store);
  if (!session) return null;
  if (session.role === 'admin' || session.role === 'student') {
    return session;
  }
  return null;
}

function requireAuthenticatedUser(req: Request, res: Response, next: NextFunction): void {
  const store = ensureStoreInitialized();
  const session = getAuthenticatedUserSession(req, store);
  if (!session) {
    res.status(401).json({
      error: 'Bạn cần đăng nhập tài khoản học sinh hoặc Quản trị viên để thực hiện bài thi online.',
    });
    return;
  }
  next();
}

function sanitizeStudentForResponse(s: StudentAccountRecord) {
  return {
    id: s.id,
    username: s.username,
    fullName: s.fullName,
    className: s.className,
    isActive: s.isActive,
    notes: s.notes,
    createdAt: s.createdAt,
    ...(s.lastLoginAt ? { lastLoginAt: s.lastLoginAt } : {}),
    evaluations: [...(s.evaluations ?? [])].sort((a, b) => b.date.localeCompare(a.date)),
  };
}

function sanitizeExamForClient(
  exam: ExamRecord,
  session: VerifiedSession | null,
  includeSolutionsForReview = false,
): ExamRecord & { attemptCount: number } {
  const isAdmin = session?.role === 'admin';
  const revealSolutions = isAdmin || includeSolutionsForReview;
  const accessMode: ExamAccessMode = exam.accessMode === 'class_code' ? 'class_code' : 'accounts';
  const requiresClassCode = accessMode === 'class_code' && Boolean(exam.classCode);

  const visibleAttempts = isAdmin
    ? exam.attempts
    : session?.role === 'student'
      ? exam.attempts.filter((a) => a.studentAccountId === session.sub)
      : [];

  const visibleQuestions: ExamQuestion[] = revealSolutions
    ? exam.questions
    : exam.questions.map((q) => {
        const type = getQuestionType(q);
        return {
          id: q.id,
          loai_cau_hoi: type,
          prompt: q.prompt,
          ...(q.imageUrl ? { imageUrl: q.imageUrl } : {}),
          maxPoints: getQuestionMaxPoints(q),
          options: q.options,
          correctOptionId: '',
          ...(q.trueFalseItems
            ? {
                trueFalseItems: q.trueFalseItems.map((item) => ({
                  id: item.id,
                  label: item.label,
                  text: item.text,
                })),
              }
            : {}),
        };
      });

  const { classCode: storedClassCode, ...restExam } = exam;
  return {
    ...restExam,
    accessMode,
    requiresClassCode,
    ...(isAdmin && storedClassCode ? { classCode: storedClassCode } : {}),
    shuffleQuestions: Boolean(exam.shuffleQuestions),
    shuffleOptions: Boolean(exam.shuffleOptions),
    maxTabSwitches: Math.max(1, Math.min(10, Number(exam.maxTabSwitches) || 3)),
    resultsPublished: exam.resultsPublished !== false,
    questions: visibleQuestions,
    attemptCount: exam.attempts.length,
    attempts: visibleAttempts,
  };
}

function normalizeQuestionListInput(rawQuestions: unknown[]): ExamQuestion[] {
  return rawQuestions
    .map((raw, qIdx): ExamQuestion | null => {
      if (!raw || typeof raw !== 'object') return null;
      const q = raw as Partial<ExamQuestion>;
      const type = getQuestionType({ loai_cau_hoi: q.loai_cau_hoi });
      const prompt = typeof q.prompt === 'string' ? q.prompt.trim() : '';
      const imageUrl = sanitizeImageUrl(q.imageUrl);
      const explanation =
        typeof q.explanation === 'string' && q.explanation.trim() ? q.explanation.trim() : undefined;
      const explanationImageUrl = sanitizeImageUrl(q.explanationImageUrl);
      const qId = `q-${qIdx + 1}`;
      const maxPoints = getQuestionMaxPoints({ loai_cau_hoi: type, maxPoints: q.maxPoints });

      if (!prompt && !imageUrl) return null;

      if (type === 'dung_sai') {
        const rawTf = Array.isArray(q.trueFalseItems) ? q.trueFalseItems : [];
        const trueFalseItems: TrueFalseSubItem[] = rawTf
          .map((item, idx) => ({
            id: (typeof item.id === 'string' && item.id.trim() ? item.id : String.fromCharCode(97 + idx)).toLowerCase(),
            label: (typeof item.label === 'string' && item.label.trim() ? item.label : String.fromCharCode(97 + idx)).toLowerCase(),
            text: typeof item.text === 'string' ? item.text.trim() : '',
            isCorrect: Boolean(item.isCorrect),
          }))
          .filter((item) => item.text.length > 0)
          .slice(0, 4);

        if (trueFalseItems.length < 2) return null;

        return {
          id: qId,
          loai_cau_hoi: 'dung_sai',
          prompt: prompt || 'Xét tính đúng/sai của các mệnh đề sau:',
          ...(imageUrl ? { imageUrl } : {}),
          maxPoints: 1,
          options: [],
          correctOptionId: '',
          trueFalseItems,
          ...(explanation ? { explanation } : {}),
          ...(explanationImageUrl ? { explanationImageUrl } : {}),
        };
      }

      if (type === 'tra_loi_ngan') {
        const shortAnswerCorrect =
          typeof q.shortAnswerCorrect === 'string' ? q.shortAnswerCorrect.trim() : '';
        if (!shortAnswerCorrect) return null;

        return {
          id: qId,
          loai_cau_hoi: 'tra_loi_ngan',
          prompt: prompt || 'Điền đáp án trả lời ngắn:',
          ...(imageUrl ? { imageUrl } : {}),
          maxPoints,
          options: [],
          correctOptionId: '',
          shortAnswerCorrect,
          ...(explanation ? { explanation } : {}),
          ...(explanationImageUrl ? { explanationImageUrl } : {}),
        };
      }

      if (type === 'tu_luan') {
        return {
          id: qId,
          loai_cau_hoi: 'tu_luan',
          prompt: prompt || 'Giải bài tập tự luận và tải ảnh bài làm:',
          ...(imageUrl ? { imageUrl } : {}),
          maxPoints,
          options: [],
          correctOptionId: '',
          ...(explanation ? { explanation } : {}),
          ...(explanationImageUrl ? { explanationImageUrl } : {}),
        };
      }

      // Default: trac_nghiem
      const mappedOptions = Array.isArray(q.options)
        ? q.options
            .map((opt, oIdx) => ({
              rawId: typeof opt.id === 'string' ? opt.id.trim() : '',
              id: `o-${oIdx + 1}`,
              label: (typeof opt.label === 'string' && opt.label.trim()
                ? opt.label
                : String.fromCharCode(65 + oIdx)
              )
                .trim()
                .toUpperCase(),
              text: typeof opt.text === 'string' ? opt.text.trim() : '',
            }))
            .filter((o) => o.text.length > 0)
        : [];
      if (mappedOptions.length < 2) return null;

      const wantedKey =
        typeof q.correctOptionId === 'string' ? q.correctOptionId.trim() : '';
      const matchedOpt =
        mappedOptions.find(
          (o) =>
            o.id === wantedKey ||
            (o.rawId && o.rawId === wantedKey) ||
            o.label === wantedKey.toUpperCase(),
        ) ?? mappedOptions[0];

      const options = mappedOptions.map(({ id, label, text }) => ({ id, label, text }));

      return {
        id: qId,
        loai_cau_hoi: 'trac_nghiem',
        prompt: prompt || 'Chọn đáp án đúng:',
        ...(imageUrl ? { imageUrl } : {}),
        maxPoints,
        options,
        correctOptionId: matchedOpt.id,
        ...(explanation ? { explanation } : {}),
        ...(explanationImageUrl ? { explanationImageUrl } : {}),
      };
    })
    .filter((q): q is ExamQuestion => q !== null);
}

function htmlWithImageMarkersToLines(html: string): string {
  return html
    .replace(/<img[^>]*src=["']([^"']+)["'][^>]*>/gi, '\n[[IMAGE:$1]]\n')
    .replace(/<\/(p|div|li|tr|h[1-6])>/gi, '\n')
    .replace(/<br\s*\/?>/gi, '\n')
    .replace(/<\/td>/gi, ' ')
    .replace(/<[^>]+>/g, '')
    .replace(/&nbsp;/gi, ' ')
    .replace(/&amp;/gi, '&')
    .replace(/&lt;/gi, '<')
    .replace(/&gt;/gi, '>')
    .replace(/&quot;/gi, '"')
    .replace(/&#39;/gi, "'");
}

function resolveConfinedPath(baseDir: string, storedFileName: string): string | null {
  const resolved = path.resolve(baseDir, storedFileName);
  if (!resolved.startsWith(baseDir + path.sep)) return null;
  return resolved;
}

async function createApp() {
  ensureStoreInitialized();
  const app = express();
  app.use(express.json({ limit: '5mb' }));

  // ---------------- AUTH (ADMIN & STUDENT RBAC) API ----------------
  app.get('/api/auth/status', (req: Request, res: Response) => {
    const store = ensureStoreInitialized();
    const mode = getAdminAuthMode(store);
    const session = verifySessionToken(extractBearerToken(req), store);
    res.json({
      isAdmin: session?.role === 'admin',
      role: session ? session.role : 'guest',
      student:
        session?.role === 'student'
          ? {
              id: session.sub,
              username: session.username,
              fullName: session.fullName,
              className: session.className,
            }
          : null,
      isConfigured: mode !== 'unclaimed',
      mode,
    });
  });

  app.post('/api/auth/setup-admin', (req: Request, res: Response) => {
    const store = ensureStoreInitialized();
    const mode = getAdminAuthMode(store);
    if (mode !== 'unclaimed') {
      res.status(409).json({
        error: 'Mật khẩu Quản trị viên đã được thiết lập trước đó. Vui lòng dùng biểu mẫu đăng nhập.',
      });
      return;
    }

    const passcode = typeof req.body?.passcode === 'string' ? req.body.passcode.trim() : '';
    if (passcode.length < 6) {
      res.status(400).json({ error: 'Mật khẩu Admin cần tối thiểu 6 ký tự.' });
      return;
    }

    store.adminCredential = hashAdminPasscode(passcode);
    saveStore(store);

    const token = issueAdminToken();
    res.status(201).json({
      token,
      isAdmin: true,
      role: 'admin',
      student: null,
      isConfigured: true,
      mode: 'claimed',
    });
  });

  app.post('/api/auth/login', (req: Request, res: Response) => {
    const store = ensureStoreInitialized();
    const mode = getAdminAuthMode(store);
    if (mode === 'unclaimed') {
      res.status(400).json({
        error: 'Hệ thống chưa thiết lập mật khẩu Admin lần đầu. Vui lòng thiết lập mật khẩu Admin trước.',
      });
      return;
    }

    const passcode = typeof req.body?.passcode === 'string' ? req.body.passcode.trim() : '';
    if (!passcode) {
      res.status(400).json({ error: 'Vui lòng nhập mật khẩu Quản trị viên.' });
      return;
    }

    const envPasscode = getEnvAdminPasscode();
    const valid =
      mode === 'env'
        ? constantTimeStringEqual(passcode, envPasscode)
        : Boolean(store.adminCredential && verifyStoredPasscode(passcode, store.adminCredential));

    if (!valid) {
      res.status(401).json({ error: 'Mật khẩu Quản trị viên không chính xác.' });
      return;
    }

    const token = issueAdminToken();
    res.json({
      token,
      isAdmin: true,
      role: 'admin',
      student: null,
      isConfigured: true,
      mode,
    });
  });

  app.post('/api/auth/student-login', (req: Request, res: Response) => {
    const store = ensureStoreInitialized();
    const username = typeof req.body?.username === 'string' ? req.body.username.trim().toLowerCase() : '';
    const password = typeof req.body?.password === 'string' ? req.body.password : '';

    if (!username || !password) {
      res.status(400).json({ error: 'Vui lòng nhập tên đăng nhập và mật khẩu học sinh.' });
      return;
    }

    const account = store.studentAccounts.find(
      (s) => s.username.toLowerCase() === username,
    );
    if (!account || !verifyScryptSecret(password, account.passwordSalt, account.passwordHash)) {
      res.status(401).json({ error: 'Tên đăng nhập hoặc mật khẩu học sinh không đúng.' });
      return;
    }

    if (!account.isActive) {
      res.status(403).json({
        error: 'Tài khoản học sinh này đang tạm khóa. Vui lòng liên hệ Quản trị viên để kích hoạt lại.',
      });
      return;
    }

    account.lastLoginAt = new Date().toISOString();
    saveStore(store);

    const token = issueStudentToken(account);
    const mode = getAdminAuthMode(store);
    res.json({
      token,
      isAdmin: false,
      role: 'student',
      student: {
        id: account.id,
        username: account.username,
        fullName: account.fullName,
        className: account.className,
      },
      isConfigured: mode !== 'unclaimed',
      mode,
    });
  });

  app.post('/api/auth/logout', (req: Request, res: Response) => {
    const verified = verifySessionToken(extractBearerToken(req));
    if (verified) {
      revokedTokenIds.add(verified.jti);
    }
    res.json({ ok: true });
  });

  // ---------------- STUDENT ACCOUNTS & DAILY EVALUATIONS API (ADMIN ONLY) ----------------
  app.get('/api/students', requireAdmin, (_req: Request, res: Response) => {
    const store = ensureStoreInitialized();
    res.json({
      students: store.studentAccounts.map(sanitizeStudentForResponse),
    });
  });

  app.post('/api/students', requireAdmin, (req: Request, res: Response) => {
    const body = req.body as {
      username?: string;
      fullName?: string;
      className?: string;
      password?: string;
      notes?: string;
    };

    const rawUsername = typeof body.username === 'string' ? body.username.trim().toLowerCase() : '';
    const fullName = typeof body.fullName === 'string' ? body.fullName.trim() : '';
    const className = typeof body.className === 'string' ? body.className.trim() : '';
    const password = typeof body.password === 'string' ? body.password.trim() : '';
    const notes = typeof body.notes === 'string' ? body.notes.trim() : '';

    if (!/^[a-z0-9_.-]{3,32}$/.test(rawUsername)) {
      res.status(400).json({
        error: 'Tên đăng nhập học sinh phải từ 3–32 ký tự (chữ thường, số, dấu gạch dưới hoặc dấu chấm).',
      });
      return;
    }
    if (!fullName) {
      res.status(400).json({ error: 'Vui lòng nhập họ tên học sinh.' });
      return;
    }
    if (password.length < 6) {
      res.status(400).json({ error: 'Mật khẩu cấp cho học sinh cần tối thiểu 6 ký tự.' });
      return;
    }

    const store = ensureStoreInitialized();
    if (store.studentAccounts.some((s) => s.username.toLowerCase() === rawUsername)) {
      res.status(409).json({ error: `Tên đăng nhập "${rawUsername}" đã tồn tại.` });
      return;
    }

    const { salt, hash } = hashPasswordScrypt(password);
    const created: StudentAccountRecord = {
      id: `stu-${crypto.randomUUID().slice(0, 8)}`,
      username: rawUsername,
      fullName,
      className: className || 'Tự do',
      passwordSalt: salt,
      passwordHash: hash,
      isActive: true,
      notes,
      createdAt: new Date().toISOString(),
      evaluations: [],
    };

    store.studentAccounts.unshift(created);
    saveStore(store);
    res.status(201).json({ student: sanitizeStudentForResponse(created) });
  });

  app.patch('/api/students/:id', requireAdmin, (req: Request, res: Response) => {
    const store = ensureStoreInitialized();
    const student = store.studentAccounts.find((s) => s.id === req.params.id);
    if (!student) {
      res.status(404).json({ error: 'Không tìm thấy tài khoản học sinh.' });
      return;
    }

    const body = req.body as {
      fullName?: string;
      className?: string;
      isActive?: boolean;
      notes?: string;
      password?: string;
    };

    if (typeof body.fullName === 'string' && body.fullName.trim()) {
      student.fullName = body.fullName.trim();
    }
    if (typeof body.className === 'string') {
      student.className = body.className.trim() || 'Tự do';
    }
    if (typeof body.isActive === 'boolean') {
      student.isActive = body.isActive;
    }
    if (typeof body.notes === 'string') {
      student.notes = body.notes.trim();
    }
    if (typeof body.password === 'string' && body.password.trim().length > 0) {
      const cleanPass = body.password.trim();
      if (cleanPass.length < 6) {
        res.status(400).json({ error: 'Mật khẩu mới của học sinh cần tối thiểu 6 ký tự.' });
        return;
      }
      const { salt, hash } = hashPasswordScrypt(cleanPass);
      student.passwordSalt = salt;
      student.passwordHash = hash;
    }

    saveStore(store);
    res.json({ student: sanitizeStudentForResponse(student) });
  });

  app.delete('/api/students/:id', requireAdmin, (req: Request, res: Response) => {
    const store = ensureStoreInitialized();
    const before = store.studentAccounts.length;
    store.studentAccounts = store.studentAccounts.filter((s) => s.id !== req.params.id);
    if (store.studentAccounts.length === before) {
      res.status(404).json({ error: 'Không tìm thấy tài khoản học sinh cần xóa.' });
      return;
    }
    saveStore(store);
    res.json({ ok: true });
  });

  app.post('/api/students/:id/evaluations', requireAdmin, (req: Request, res: Response) => {
    const store = ensureStoreInitialized();
    const student = store.studentAccounts.find((s) => s.id === req.params.id);
    if (!student) {
      res.status(404).json({ error: 'Không tìm thấy tài khoản học sinh.' });
      return;
    }

    const body = req.body as {
      date?: string;
      rating?: DailyEvaluationRating;
      note?: string;
    };

    const date = typeof body.date === 'string' ? body.date.trim() : '';
    const note = typeof body.note === 'string' ? body.note.trim() : '';
    const validRatings = new Set<DailyEvaluationRating>([
      'xuat_sac',
      'tot',
      'kha',
      'can_co_gang',
    ]);
    const rating: DailyEvaluationRating = validRatings.has(body.rating as DailyEvaluationRating)
      ? (body.rating as DailyEvaluationRating)
      : 'tot';

    if (!/^\d{4}-\d{2}-\d{2}$/.test(date)) {
      res.status(400).json({ error: 'Ngày đánh giá không hợp lệ (định dạng YYYY-MM-DD).' });
      return;
    }
    if (!note) {
      res.status(400).json({ error: 'Vui lòng nhập nội dung đánh giá cho học sinh.' });
      return;
    }

    const evaluation: StudentDailyEvaluationRecord = {
      id: `eval-${crypto.randomUUID().slice(0, 8)}`,
      date,
      rating,
      note,
      createdAt: new Date().toISOString(),
    };

    student.evaluations = [evaluation, ...(student.evaluations ?? [])];
    saveStore(store);
    res.status(201).json({
      evaluation,
      student: sanitizeStudentForResponse(student),
    });
  });

  app.delete('/api/students/:id/evaluations/:evalId', requireAdmin, (req: Request, res: Response) => {
    const store = ensureStoreInitialized();
    const student = store.studentAccounts.find((s) => s.id === req.params.id);
    if (!student) {
      res.status(404).json({ error: 'Không tìm thấy tài khoản học sinh.' });
      return;
    }

    const before = (student.evaluations ?? []).length;
    student.evaluations = (student.evaluations ?? []).filter((e) => e.id !== req.params.evalId);
    if (student.evaluations.length === before) {
      res.status(404).json({ error: 'Không tìm thấy bản ghi đánh giá cần xóa.' });
      return;
    }
    saveStore(store);
    res.json({ student: sanitizeStudentForResponse(student) });
  });

  // ---------------- MEDIA IMAGE STORAGE API (SHORT URL, NO DB BASE64) ----------------
  const saveUploadedImageFile = async (file: Express.Multer.File | undefined, prefix: string) => {
    if (!file) {
      throw Object.assign(new Error('Chưa có tệp ảnh nào được tải lên.'), { statusCode: 400 });
    }
    const origExt = getExt(file.originalname || '');
    const ext = IMAGE_MIME_BY_EXT[origExt]
      ? origExt
      : IMAGE_EXT_BY_MIME[file.mimetype?.toLowerCase() || ''] || '';
    if (!ext) {
      await fs.promises.unlink(file.path).catch(() => {});
      throw Object.assign(
        new Error('Chỉ hỗ trợ ảnh định dạng PNG, JPG, JPEG, WEBP hoặc GIF.'),
        { statusCode: 400 },
      );
    }
    const storedName = `${prefix}-${crypto.randomUUID().slice(0, 12)}${ext}`;
    const destPath = path.join(IMAGES_DIR, storedName);
    await fs.promises.copyFile(file.path, destPath);
    await fs.promises.unlink(file.path).catch(() => {});
    return `/api/media/images/${storedName}`;
  };

  app.post('/api/uploads/exam-image', requireAdmin, uploadTemp.single('image'), async (req: Request, res: Response) => {
    try {
      const url = await saveUploadedImageFile(req.file, 'qimg');
      res.status(201).json({ url });
    } catch (err) {
      const status = (err as Error & { statusCode?: number }).statusCode || 500;
      res.status(status).json({ error: err instanceof Error ? err.message : 'Lỗi tải ảnh đề thi.' });
    }
  });

  app.post('/api/uploads/essay-image', requireAuthenticatedUser, uploadTemp.single('image'), async (req: Request, res: Response) => {
    try {
      const url = await saveUploadedImageFile(req.file, 'essay');
      res.status(201).json({ url });
    } catch (err) {
      const status = (err as Error & { statusCode?: number }).statusCode || 500;
      res.status(status).json({ error: err instanceof Error ? err.message : 'Lỗi tải ảnh bài làm tự luận.' });
    }
  });

  app.get('/api/media/images/:fileName', (req: Request, res: Response) => {
    const safeName = path.basename(String(req.params.fileName || ''));
    const ext = getExt(safeName);
    const mime = IMAGE_MIME_BY_EXT[ext];
    if (!safeName || !mime) {
      res.status(400).json({ error: 'Tên tệp ảnh không hợp lệ.' });
      return;
    }

    const filePath = resolveConfinedPath(IMAGES_DIR, safeName);
    if (!filePath || !fs.existsSync(filePath)) {
      res.status(404).json({ error: 'Không tìm thấy tệp ảnh.' });
      return;
    }

    res.setHeader('Content-Type', mime);
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Cache-Control', 'public, max-age=86400');
    fs.createReadStream(filePath).pipe(res);
  });

  // ---------------- EXAMS API ----------------
  app.get('/api/exams', (req: Request, res: Response) => {
    const store = ensureStoreInitialized();
    const session = verifySessionToken(extractBearerToken(req), store);
    const exams = store.exams.map((exam) => sanitizeExamForClient(exam, session));
    res.json({ exams });
  });

  // ---------------- ANALYTICS API (ADMIN ONLY) ----------------
  app.get('/api/analytics', requireAdmin, (_req: Request, res: Response) => {
    const store = ensureStoreInitialized();
    const exams = store.exams.map((exam) => ({
      ...exam,
      attemptCount: exam.attempts.length,
    }));
    res.json({
      exams,
      questionReports: store.questionReports ?? [],
    });
  });

  app.get('/api/analytics/report.pdf', requireAdmin, async (req: Request, res: Response) => {
    try {
      const store = ensureStoreInitialized();
      const range = normalizeAnalyticsTimeRange(req.query.range);
      const now = new Date();
      const pdfBuffer = await generateAnalyticsPdfBuffer(store.exams as never[], range, now);
      const dateStamp = now.toISOString().slice(0, 10);
      const fileName = `folionote-thong-ke-${range}-${dateStamp}.pdf`;
      const encodedName = encodeURIComponent(fileName);

      res.setHeader('Content-Type', 'application/pdf');
      res.setHeader(
        'Content-Disposition',
        `attachment; filename*=UTF-8''${encodedName}`,
      );
      res.setHeader('Cache-Control', 'no-store');
      res.send(pdfBuffer);
    } catch (err) {
      const msg =
        err instanceof Error ? err.message : 'Không thể tạo tệp báo cáo thống kê PDF.';
      res.status(500).json({ error: msg });
    }
  });

  // ONLY Admin can create or edit online exams
  app.post('/api/exams', requireAdmin, (req: Request, res: Response) => {
    const body = req.body as Partial<ExamRecord>;
    const title = typeof body.title === 'string' ? body.title.trim() : '';
    const subject = typeof body.subject === 'string' ? body.subject.trim() : '';
    const description = typeof body.description === 'string' ? body.description.trim() : '';
    const authorName = typeof body.authorName === 'string' ? body.authorName.trim() : '';
    const durationMinutes = Number(body.durationMinutes) || 15;
    const rawQuestions = Array.isArray(body.questions) ? body.questions : [];
    const accessMode: ExamAccessMode = body.accessMode === 'class_code' ? 'class_code' : 'accounts';
    const classCode =
      accessMode === 'class_code' && typeof body.classCode === 'string'
        ? body.classCode.trim().toUpperCase()
        : '';

    if (!title) {
      res.status(400).json({ error: 'Vui lòng nhập tiêu đề đề thi.' });
      return;
    }
    if (accessMode === 'class_code' && !classCode) {
      res.status(400).json({ error: 'Vui lòng nhập mã lớp khi chọn chế độ Chỉ dành cho học sinh có mã lớp.' });
      return;
    }

    const cleanQuestions = normalizeQuestionListInput(rawQuestions);
    if (cleanQuestions.length === 0) {
      res.status(400).json({
        error: 'Đề thi cần ít nhất 1 câu hỏi hợp lệ (Trắc nghiệm, Đúng/Sai, Trả lời ngắn hoặc Tự luận).',
      });
      return;
    }

    const store = ensureStoreInitialized();
    const newExam: ExamRecord = {
      id: `exam-${crypto.randomUUID().slice(0, 8)}`,
      title,
      subject: subject || 'Tổng hợp',
      description: description || `Đề luyện tập gồm ${cleanQuestions.length} câu hỏi trực tuyến.`,
      authorName: authorName || 'Quản trị viên',
      durationMinutes: Math.max(1, Math.min(240, Math.round(durationMinutes))),
      createdAt: new Date().toISOString(),
      accessMode,
      ...(classCode ? { classCode } : {}),
      requiresClassCode: accessMode === 'class_code' && Boolean(classCode),
      shuffleQuestions: Boolean(body.shuffleQuestions),
      shuffleOptions: Boolean(body.shuffleOptions),
      maxTabSwitches: Math.max(1, Math.min(10, Math.round(Number(body.maxTabSwitches) || 3))),
      resultsPublished: body.resultsPublished !== false,
      questions: cleanQuestions,
      attempts: [],
    };

    store.exams.unshift(newExam);
    saveStore(store);
    res.status(201).json({ exam: newExam });
  });

  app.put('/api/exams/:id', requireAdmin, (req: Request, res: Response) => {
    const store = ensureStoreInitialized();
    const exam = store.exams.find((e) => e.id === req.params.id);
    if (!exam) {
      res.status(404).json({ error: 'Không tìm thấy đề thi cần cập nhật.' });
      return;
    }

    const body = req.body as Partial<ExamRecord>;
    const title = typeof body.title === 'string' ? body.title.trim() : exam.title;
    const rawQuestions = Array.isArray(body.questions) ? body.questions : [];
    const cleanQuestions = normalizeQuestionListInput(rawQuestions);

    if (!title || cleanQuestions.length === 0) {
      res.status(400).json({ error: 'Tiêu đề và danh sách câu hỏi hợp lệ không được để trống.' });
      return;
    }

    const accessMode: ExamAccessMode = body.accessMode === 'class_code' ? 'class_code' : 'accounts';
    const classCode =
      accessMode === 'class_code' && typeof body.classCode === 'string'
        ? body.classCode.trim().toUpperCase()
        : '';
    if (accessMode === 'class_code' && !classCode) {
      res.status(400).json({ error: 'Vui lòng nhập mã lớp khi chọn chế độ riêng tư theo mã lớp.' });
      return;
    }

    exam.title = title;
    exam.subject = typeof body.subject === 'string' && body.subject.trim() ? body.subject.trim() : exam.subject;
    exam.description = typeof body.description === 'string' ? body.description.trim() : exam.description;
    exam.authorName = typeof body.authorName === 'string' && body.authorName.trim() ? body.authorName.trim() : exam.authorName;
    exam.durationMinutes = Math.max(1, Math.min(240, Math.round(Number(body.durationMinutes) || exam.durationMinutes)));
    exam.accessMode = accessMode;
    if (classCode) {
      exam.classCode = classCode;
    } else {
      delete exam.classCode;
    }
    exam.requiresClassCode = accessMode === 'class_code' && Boolean(classCode);
    exam.shuffleQuestions = Boolean(body.shuffleQuestions);
    exam.shuffleOptions = Boolean(body.shuffleOptions);
    exam.maxTabSwitches = Math.max(1, Math.min(10, Math.round(Number(body.maxTabSwitches) || 3)));
    exam.resultsPublished = body.resultsPublished !== false;
    exam.questions = cleanQuestions;

    saveStore(store);
    res.json({ exam });
  });

  // Start / resume server-synchronized exam timer (requires authenticated account)
  app.post('/api/exams/:id/start', requireAuthenticatedUser, (req: Request, res: Response) => {
    const store = ensureStoreInitialized();
    const exam = store.exams.find((e) => e.id === req.params.id);
    if (!exam) {
      res.status(404).json({ error: 'Không tìm thấy đề thi này.' });
      return;
    }

    const session = getAuthenticatedUserSession(req, store)!;
    const isAdmin = session.role === 'admin';
    const providedClassCode =
      typeof req.body?.classCode === 'string' ? req.body.classCode.trim().toUpperCase() : '';

    if (exam.accessMode === 'class_code' && exam.classCode && !isAdmin) {
      if (!providedClassCode || providedClassCode !== exam.classCode.trim().toUpperCase()) {
        res.status(403).json({
          error: 'Mã lớp không chính xác. Vui lòng nhập đúng mã lớp do giáo viên cung cấp.',
          code: 'INVALID_CLASS_CODE',
        });
        return;
      }
    }

    if (!store.examSessions) store.examSessions = {};
    const userKey = isAdmin ? 'admin' : String(session.sub || session.username || 'user');
    const sessionKey = `${exam.id}::${userKey}`;
    const nowMs = Date.now();
    const forceRestart = Boolean(req.body?.restart);
    const existing = store.examSessions[sessionKey];

    let record: ExamSessionRecord;
    if (!forceRestart && existing && existing.expiresAtMs > nowMs) {
      record = existing;
    } else {
      const durationMs = Math.max(1, exam.durationMinutes) * 60 * 1000;
      record = {
        sessionId: `es-${crypto.randomUUID().slice(0, 10)}`,
        examId: exam.id,
        userKey,
        startedAtMs: nowMs,
        expiresAtMs: nowMs + durationMs,
        durationMinutes: exam.durationMinutes,
      };
      store.examSessions[sessionKey] = record;
      saveStore(store);
    }

    const startPayload: ExamStartSession = {
      sessionId: record.sessionId,
      examId: record.examId,
      startedAt: new Date(record.startedAtMs).toISOString(),
      expiresAt: new Date(record.expiresAtMs).toISOString(),
      durationMinutes: record.durationMinutes,
      serverNow: new Date(nowMs).toISOString(),
      remainingSeconds: Math.max(0, Math.floor((record.expiresAtMs - nowMs) / 1000)),
    };

    res.json({ session: startPayload });
  });

  app.post('/api/exams/:id/submit', requireAuthenticatedUser, (req: Request, res: Response) => {
    const store = ensureStoreInitialized();
    const exam = store.exams.find((e) => e.id === req.params.id);
    if (!exam) {
      res.status(404).json({ error: 'Không tìm thấy đề thi này.' });
      return;
    }

    const session = getAuthenticatedUserSession(req, store)!;
    const isAdmin = session.role === 'admin';
    const userKey = isAdmin ? 'admin' : String(session.sub || session.username || 'user');
    const sessionKey = `${exam.id}::${userKey}`;
    const activeExamSession = store.examSessions?.[sessionKey];

    if (exam.accessMode === 'class_code' && exam.classCode && !isAdmin && !activeExamSession) {
      const providedClassCode =
        typeof req.body?.classCode === 'string' ? req.body.classCode.trim().toUpperCase() : '';
      if (!providedClassCode || providedClassCode !== exam.classCode.trim().toUpperCase()) {
        res.status(403).json({
          error: 'Đề thi yêu cầu mã lớp hợp lệ để nộp bài.',
          code: 'INVALID_CLASS_CODE',
        });
        return;
      }
    }

    const studentAccount =
      session.role === 'student' && session.sub
        ? store.studentAccounts.find((s) => s.id === session.sub)
        : undefined;

    const studentName =
      session.role === 'student' && (studentAccount?.fullName || session.fullName)
        ? studentAccount?.fullName || session.fullName || 'Học sinh'
        : isAdmin
          ? typeof req.body?.studentName === 'string' && req.body.studentName.trim()
            ? req.body.studentName.trim()
            : 'Quản trị viên (Thi thử)'
          : 'Học sinh';

    const studentClassName =
      studentAccount?.className || session.className || (isAdmin ? 'Admin' : 'Tự do');

    const answers =
      req.body?.answers && typeof req.body.answers === 'object'
        ? (req.body.answers as Record<string, string | QuestionSubmissionPayload>)
        : {};

    const nowMs = Date.now();
    const computedDurationSec = activeExamSession
      ? Math.max(1, Math.min(exam.durationMinutes * 60 + 60, Math.round((nowMs - activeExamSession.startedAtMs) / 1000)))
      : Math.max(1, Math.round(Number(req.body?.durationSeconds) || 0)) || undefined;

    const tabSwitchCount = Math.max(
      0,
      Math.min(50, Math.round(Number(req.body?.tabSwitchCount) || 0)),
    );
    const rawReason = req.body?.autoSubmittedReason;
    const autoSubmittedReason: 'manual' | 'timeout' | 'tab_limit' =
      rawReason === 'timeout' || rawReason === 'tab_limit' ? rawReason : 'manual';

    if (store.examSessions && store.examSessions[sessionKey]) {
      delete store.examSessions[sessionKey];
    }

    const graded = gradeExamSubmission(exam, answers);
    const attempt: ExamAttempt = {
      id: `att-${crypto.randomUUID().slice(0, 8)}`,
      ...(session.role === 'student' && session.sub
        ? {
            studentAccountId: session.sub,
            studentUsername: session.username,
          }
        : {}),
      studentName,
      studentClassName,
      score: graded.score,
      total: graded.total,
      percentage: graded.percentage,
      mcScore: graded.mcScore,
      tfScore: graded.tfScore,
      shortScore: graded.shortScore,
      essayScore: graded.essayScore,
      ...(computedDurationSec ? { durationSeconds: computedDurationSec } : {}),
      tabSwitchCount,
      autoSubmittedReason,
      submittedAt: new Date(nowMs).toISOString(),
      gradingStatus: graded.hasPendingManual ? 'pending_manual' : 'auto_graded',
      details: graded.details,
    };

    exam.attempts.unshift(attempt);
    if (exam.attempts.length > 200) {
      exam.attempts = exam.attempts.slice(0, 200);
    }
    saveStore(store);

    const publishSolutions = isAdmin || exam.resultsPublished !== false;
    const sanitizedDetails = publishSolutions
      ? graded.details
      : graded.details.map((d) => ({
          questionId: d.questionId,
          loai_cau_hoi: d.loai_cau_hoi,
          earnedPoints: d.earnedPoints,
          maxPoints: d.maxPoints,
          isCorrect: d.isCorrect,
          pendingManualGrade: d.pendingManualGrade,
          selectedOptionId: d.selectedOptionId,
          trueFalseSelections: d.trueFalseSelections,
          shortAnswerText: d.shortAnswerText,
          essayImageUrls: d.essayImageUrls,
        }));

    res.json({
      attempt: publishSolutions ? attempt : { ...attempt, details: sanitizedDetails },
      result: {
        score: graded.score,
        total: graded.total,
        percentage: graded.percentage,
        hasPendingManual: graded.hasPendingManual,
        details: sanitizedDetails,
      },
    });
  });

  // Review a previously submitted attempt with full answers & explanations
  app.get(
    '/api/exams/:examId/attempts/:attemptId/review',
    requireAuthenticatedUser,
    (req: Request, res: Response) => {
      const store = ensureStoreInitialized();
      const exam = store.exams.find((e) => e.id === req.params.examId);
      if (!exam) {
        res.status(404).json({ error: 'Không tìm thấy đề thi.' });
        return;
      }

      const attempt = exam.attempts.find((a) => a.id === req.params.attemptId);
      if (!attempt) {
        res.status(404).json({ error: 'Không tìm thấy bài làm cần xem lại.' });
        return;
      }

      const session = getAuthenticatedUserSession(req, store)!;
      const isAdmin = session.role === 'admin';
      if (!isAdmin && attempt.studentAccountId !== session.sub) {
        res.status(403).json({ error: 'Bạn chỉ có thể xem lại bài làm của chính mình.' });
        return;
      }

      const allowSolutions = isAdmin || exam.resultsPublished !== false;
      res.json({
        exam: sanitizeExamForClient(exam, session, allowSolutions),
        attempt,
      });
    },
  );

  // Student / user question error report
  app.post('/api/exams/:id/report-error', requireAuthenticatedUser, (req: Request, res: Response) => {
    const store = ensureStoreInitialized();
    const exam = store.exams.find((e) => e.id === req.params.id);
    if (!exam) {
      res.status(404).json({ error: 'Không tìm thấy đề thi.' });
      return;
    }

    const questionId = typeof req.body?.questionId === 'string' ? req.body.questionId.trim() : '';
    const questionIndex = Math.max(1, Math.round(Number(req.body?.questionIndex) || 1));
    const reason = typeof req.body?.reason === 'string' ? req.body.reason.trim().slice(0, 500) : '';
    if (!questionId || !reason) {
      res.status(400).json({ error: 'Vui lòng mô tả lỗi của câu hỏi.' });
      return;
    }

    const session = getAuthenticatedUserSession(req, store)!;
    const report: QuestionErrorReport = {
      id: `rep-${crypto.randomUUID().slice(0, 8)}`,
      examId: exam.id,
      examTitle: exam.title,
      questionId,
      questionIndex,
      reporterName:
        session.role === 'student' ? session.fullName || 'Học sinh' : 'Quản trị viên',
      ...(session.username ? { reporterUsername: session.username } : {}),
      reason,
      createdAt: new Date().toISOString(),
      resolved: false,
    };

    if (!store.questionReports) store.questionReports = [];
    store.questionReports.unshift(report);
    if (store.questionReports.length > 300) {
      store.questionReports = store.questionReports.slice(0, 300);
    }
    saveStore(store);
    res.status(201).json({ report });
  });

  app.get('/api/question-reports', requireAdmin, (_req: Request, res: Response) => {
    const store = ensureStoreInitialized();
    res.json({ reports: store.questionReports ?? [] });
  });

  app.patch('/api/question-reports/:id/resolve', requireAdmin, (req: Request, res: Response) => {
    const store = ensureStoreInitialized();
    if (!store.questionReports) store.questionReports = [];
    const report = store.questionReports.find((r) => r.id === req.params.id);
    if (!report) {
      res.status(404).json({ error: 'Không tìm thấy báo lỗi câu hỏi.' });
      return;
    }
    report.resolved = typeof req.body?.resolved === 'boolean' ? req.body.resolved : !report.resolved;
    saveStore(store);
    res.json({ report });
  });

  app.patch(
    '/api/exams/:examId/attempts/:attemptId/grade',
    requireAdmin,
    (req: Request, res: Response) => {
      const store = ensureStoreInitialized();
      const exam = store.exams.find((e) => e.id === req.params.examId);
      if (!exam) {
        res.status(404).json({ error: 'Không tìm thấy đề thi.' });
        return;
      }

      const idx = exam.attempts.findIndex((a) => a.id === req.params.attemptId);
      if (idx < 0) {
        res.status(404).json({ error: 'Không tìm thấy bài nộp của học sinh.' });
        return;
      }

      const grades =
        req.body?.grades && typeof req.body.grades === 'object'
          ? (req.body.grades as Record<string, { earnedPoints: number; feedback?: string }>)
          : {};

      const updated = recalculateAttemptAfterManualGrade(exam.attempts[idx], grades);
      exam.attempts[idx] = updated;
      saveStore(store);

      res.json({ attempt: updated });
    },
  );

  app.delete('/api/exams/:id', requireAdmin, (req: Request, res: Response) => {
    const store = ensureStoreInitialized();
    const before = store.exams.length;
    store.exams = store.exams.filter((e) => e.id !== req.params.id);
    if (store.exams.length === before) {
      res.status(404).json({ error: 'Không tìm thấy đề thi cần xóa.' });
      return;
    }
    saveStore(store);
    res.json({ ok: true });
  });

  // Bulk import from Word (.docx) or plain text (.txt/.md) with automatic embedded image extraction
  app.post('/api/exams/import-word', requireAdmin, uploadTemp.single('file'), async (req: Request, res: Response) => {
    const file = req.file;
    if (!file) {
      res.status(400).json({ error: 'Vui lòng chọn tệp Word (.docx) hoặc văn bản (.txt, .md).' });
      return;
    }

    const originalName = Buffer.from(file.originalname || 'de-thi.docx', 'latin1').toString('utf8');
    const ext = getExt(originalName);

    try {
      let plainTextWithMarkers = '';
      let extractedImageCount = 0;

      if (ext === '.docx') {
        const result = await mammoth.convertToHtml(
          { path: file.path },
          {
            convertImage: mammoth.images.imgElement(async (image) => {
              const contentType = (image.contentType || 'image/png').toLowerCase();
              const imgExt = IMAGE_EXT_BY_MIME[contentType] || '.png';
              const rawBuffer = await image.read();
              const buffer = Buffer.isBuffer(rawBuffer)
                ? rawBuffer
                : Buffer.from(String(rawBuffer), 'base64');
              const storedName = `docx-${crypto.randomUUID().slice(0, 12)}${imgExt}`;
              await fs.promises.writeFile(path.join(IMAGES_DIR, storedName), buffer);
              extractedImageCount += 1;
              return { src: `/api/media/images/${storedName}` };
            }),
          },
        );
        plainTextWithMarkers = htmlWithImageMarkersToLines(result.value || '');
      } else if (ext === '.txt' || ext === '.md') {
        plainTextWithMarkers = await fs.promises.readFile(file.path, 'utf8');
      } else {
        res.status(400).json({
          error: 'Định dạng chưa hỗ trợ tách hàng loạt trực tiếp. Vui lòng dùng .docx, .txt hoặc .md (hoặc dùng Trích xuất bằng AI cho PDF).',
        });
        return;
      }

      const questions = parseExamQuestionsFromText(plainTextWithMarkers);
      res.json({
        questions,
        rawPreview: plainTextWithMarkers.trim(),
        extractedImageCount,
        suggestedTitle: path.basename(originalName, ext).replace(/[_-]+/g, ' ').trim(),
      });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Không thể đọc tệp Word/văn bản để tách câu hỏi.',
      });
    } finally {
      await fs.promises.unlink(file.path).catch(() => {});
    }
  });

  app.post('/api/exams/extract', requireAdmin, uploadTemp.single('file'), async (req: Request, res: Response) => {
    const file = req.file;
    const rawText = typeof req.body?.rawText === 'string' ? req.body.rawText.trim() : '';

    if (!file && !rawText) {
      res.status(400).json({ error: 'Vui lòng tải lên tệp đề thi hoặc dán nội dung câu hỏi.' });
      return;
    }

    let uploadedGeminiName: string | undefined;
    try {
      const ai = getGenAIClient();
      const parts: Array<{ text?: string; fileData?: { fileUri: string; mimeType: string } }> = [];

      if (file) {
        const ext = getExt(file.originalname || '');
        if (ext === '.txt' || ext === '.md') {
          const fileContent = await fs.promises.readFile(file.path, 'utf8');
          parts.push({ text: `Nội dung tệp đề thi:\n${fileContent}` });
        } else {
          const mimeType = MIME_BY_EXT[ext] || file.mimetype || 'application/pdf';
          const uploaded = await ai.files.upload({
            file: file.path,
            config: { mimeType, displayName: file.originalname },
          });
          if (!uploaded.name || !uploaded.uri) {
            throw new Error('Không thể tải tệp đề thi lên hệ thống phân tích.');
          }
          uploadedGeminiName = uploaded.name;
          parts.push({ fileData: { fileUri: uploaded.uri, mimeType } });
        }
      }

      if (rawText) {
        parts.push({ text: `Văn bản đề thi:\n${rawText}` });
      }

      parts.push({
        text: 'Hãy trích xuất toàn bộ câu hỏi từ tài liệu trên sang JSON tiếng Việt chuẩn xác, phân loại đúng loai_cau_hoi (trac_nghiem, dung_sai, tra_loi_ngan, tu_luan), giữ nguyên công thức LaTeX $...$, các phương án A/B/C/D hoặc 4 ý Đúng/Sai a/b/c/d hoặc đáp án trả lời ngắn.',
      });

      const response = await ai.models.generateContent({
        model: 'gemini-4-hydrogen',
        contents: { parts },
        config: {
          systemInstruction:
            'Bạn là trợ lý biên tập đề thi trực tuyến. Trích xuất chính xác câu hỏi, công thức LaTeX, phương án lựa chọn và đáp án đúng từ tài liệu.',
          responseMimeType: 'application/json',
          responseSchema: EXAM_EXTRACT_SCHEMA,
        },
      });

      const parsed = JSON.parse((response.text ?? '{}').trim()) as {
        title?: string;
        subject?: string;
        questions?: Array<{
          loai_cau_hoi?: string;
          prompt: string;
          options?: Array<{ label: string; text: string }>;
          correctLabel?: string;
          trueFalseItems?: Array<{ label: string; text: string; isCorrect: boolean }>;
          shortAnswerCorrect?: string;
          explanation?: string;
        }>;
      };

      const questions: ExamQuestion[] = (parsed.questions ?? []).map((q, qIdx) => {
        const type = getQuestionType({ loai_cau_hoi: q.loai_cau_hoi as QuestionType });
        if (type === 'dung_sai') {
          const tfItems = (q.trueFalseItems ?? []).slice(0, 4).map((item, idx) => ({
            id: (item.label || String.fromCharCode(97 + idx)).toLowerCase(),
            label: (item.label || String.fromCharCode(97 + idx)).toLowerCase(),
            text: item.text,
            isCorrect: Boolean(item.isCorrect),
          }));
          return {
            id: `q-${qIdx + 1}`,
            loai_cau_hoi: 'dung_sai',
            prompt: q.prompt,
            maxPoints: 1,
            options: [],
            correctOptionId: '',
            trueFalseItems: tfItems,
            explanation: q.explanation,
          };
        }
        if (type === 'tra_loi_ngan') {
          return {
            id: `q-${qIdx + 1}`,
            loai_cau_hoi: 'tra_loi_ngan',
            prompt: q.prompt,
            maxPoints: 1,
            options: [],
            correctOptionId: '',
            shortAnswerCorrect: q.shortAnswerCorrect ?? '',
            explanation: q.explanation,
          };
        }
        if (type === 'tu_luan') {
          return {
            id: `q-${qIdx + 1}`,
            loai_cau_hoi: 'tu_luan',
            prompt: q.prompt,
            maxPoints: 2,
            options: [],
            correctOptionId: '',
            explanation: q.explanation,
          };
        }

        const mappedOptions = (q.options ?? []).map((opt, oIdx) => ({
          id: `o-${oIdx + 1}`,
          label: (opt.label || String.fromCharCode(65 + oIdx)).toUpperCase(),
          text: opt.text,
        }));
        const matched = mappedOptions.find(
          (o) => o.label === (q.correctLabel || '').toUpperCase(),
        );
        return {
          id: `q-${qIdx + 1}`,
          loai_cau_hoi: 'trac_nghiem',
          prompt: q.prompt,
          maxPoints: 1,
          options: mappedOptions,
          correctOptionId: matched?.id ?? mappedOptions[0]?.id ?? 'o-1',
          explanation: q.explanation,
        };
      });

      res.json({
        title: parsed.title || '',
        subject: parsed.subject || '',
        questions,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Không thể trích xuất câu hỏi từ tài liệu.';
      res.status(500).json({ error: msg });
    } finally {
      if (file) await fs.promises.unlink(file.path).catch(() => {});
      if (uploadedGeminiName) {
        try {
          const ai = getGenAIClient();
          await ai.files.delete({ name: uploadedGeminiName });
        } catch {
          // Ignore cleanup
        }
      }
    }
  });

  // ---------------- LIBRARY (THƯ VIỆN ĐỀ THI: FOLDERS + YEAR + PDF/DOCS + ONLINE EXAMS - ADMIN ONLY) API ----------------
  app.get('/api/library', requireAdmin, (_req: Request, res: Response) => {
    const store = ensureStoreInitialized();
    res.json({
      documents: store.documents,
      customFolders: store.customFolders,
      examLinks: store.libraryExamLinks,
    });
  });

  app.post('/api/library/upload', requireAdmin, uploadTemp.array('files', 60), async (req: Request, res: Response) => {
    const files = (req.files as Express.Multer.File[]) || [];
    if (files.length === 0) {
      res.status(400).json({ error: 'Chưa có tệp tài liệu nào được chọn.' });
      return;
    }

    const rawPaths = req.body?.relativePaths;
    const relativePaths: string[] = Array.isArray(rawPaths)
      ? rawPaths.map(String)
      : typeof rawPaths === 'string'
        ? [rawPaths]
        : [];
    const customFolder =
      typeof req.body?.customFolder === 'string' ? req.body.customFolder.trim() : '';
    const examYear =
      typeof req.body?.examYear === 'string' ? req.body.examYear.trim() : '';

    const store = ensureStoreInitialized();
    const added: LibraryDocumentRecord[] = [];
    const skipped: string[] = [];

    try {
      for (let i = 0; i < files.length; i++) {
        const file = files[i];
        const originalName = Buffer.from(file.originalname || 'tai-lieu', 'latin1').toString('utf8');
        const ext = getExt(originalName);

        if (!isSupportedDocExt(ext)) {
          skipped.push(originalName);
          await fs.promises.unlink(file.path).catch(() => {});
          continue;
        }

        const rawRel = relativePaths[i] || originalName;
        const parsedRel = parseFolderPath(rawRel);
        const folderPath =
          customFolder && parsedRel !== 'Thư mục chung' && !rawRel.includes('/')
            ? customFolder
            : customFolder || parsedRel;
        const docId = `doc-${crypto.randomUUID().slice(0, 8)}`;
        const storedFileName = `${docId}${ext}`;
        const destPath = path.join(LIBRARY_DIR, storedFileName);

        await fs.promises.copyFile(file.path, destPath);
        await fs.promises.unlink(file.path).catch(() => {});

        const record: LibraryDocumentRecord = {
          id: docId,
          fileName: path.basename(originalName),
          folderPath,
          relativePath: `${folderPath}/${path.basename(originalName)}`,
          category: classifyExt(ext),
          extension: ext,
          mimeType: MIME_BY_EXT[ext] || file.mimetype || 'application/octet-stream',
          sizeBytes: file.size,
          storedFileName,
          uploadedAt: new Date().toISOString(),
          ...(examYear ? { examYear } : {}),
        };

        store.documents.unshift(record);
        added.push(record);
      }

      saveStore(store);
      res.status(201).json({ added, skipped });
    } catch (err) {
      for (const file of files) {
        await fs.promises.unlink(file.path).catch(() => {});
      }
      const msg = err instanceof Error ? err.message : 'Lỗi khi lưu tệp tài liệu.';
      res.status(500).json({ error: msg });
    }
  });

  app.get('/api/library/files/:id', requireAdmin, (req: Request, res: Response) => {
    const store = ensureStoreInitialized();
    const doc = store.documents.find((d) => d.id === req.params.id);
    if (!doc) {
      res.status(404).json({ error: 'Không tìm thấy tệp tài liệu.' });
      return;
    }

    const filePath = resolveConfinedPath(LIBRARY_DIR, doc.storedFileName);
    if (!filePath || !fs.existsSync(filePath)) {
      res.status(404).json({ error: 'Tệp vật lý không còn tồn tại trên máy chủ.' });
      return;
    }

    const isDownload = req.query.download === '1';
    res.setHeader('Content-Type', doc.mimeType || 'application/octet-stream');
    const encodedName = encodeURIComponent(doc.fileName);
    res.setHeader(
      'Content-Disposition',
      `${isDownload ? 'attachment' : 'inline'}; filename*=UTF-8''${encodedName}`,
    );
    fs.createReadStream(filePath).pipe(res);
  });

  app.delete('/api/library/files/:id', requireAdmin, async (req: Request, res: Response) => {
    const store = ensureStoreInitialized();
    const target = store.documents.find((d) => d.id === req.params.id);
    if (!target) {
      res.status(404).json({ error: 'Không tìm thấy tệp cần xóa.' });
      return;
    }

    const filePath = resolveConfinedPath(LIBRARY_DIR, target.storedFileName);
    if (filePath) {
      await fs.promises.unlink(filePath).catch(() => {});
    }
    store.documents = store.documents.filter((d) => d.id !== req.params.id);
    saveStore(store);
    res.json({ ok: true });
  });

  app.patch('/api/library/files/:id', requireAdmin, (req: Request, res: Response) => {
    const store = ensureStoreInitialized();
    const doc = store.documents.find((d) => d.id === req.params.id);
    if (!doc) {
      res.status(404).json({ error: 'Không tìm thấy tài liệu cần cập nhật.' });
      return;
    }

    const body = req.body as { examYear?: string; folderPath?: string };
    if (typeof body.examYear === 'string') {
      const trimmed = body.examYear.trim();
      if (trimmed) {
        doc.examYear = trimmed;
      } else {
        delete doc.examYear;
      }
    }
    if (typeof body.folderPath === 'string' && body.folderPath.trim()) {
      doc.folderPath = body.folderPath.trim();
      doc.relativePath = `${doc.folderPath}/${doc.fileName}`;
    }

    saveStore(store);
    res.json({ document: doc });
  });

  app.post('/api/library/folders', requireAdmin, (req: Request, res: Response) => {
    const body = req.body as Partial<CustomLibraryFolderRecord>;
    const folderPath = typeof body.folderPath === 'string' ? body.folderPath.trim() : '';
    if (!folderPath) {
      res.status(400).json({ error: 'Vui lòng nhập tên thư mục đề thi.' });
      return;
    }

    const store = ensureStoreInitialized();
    const existing = store.customFolders.find(
      (f) => f.folderPath.toLowerCase() === folderPath.toLowerCase(),
    );
    if (existing) {
      res.json({ folder: existing });
      return;
    }

    const created: CustomLibraryFolderRecord = {
      id: `fld-${crypto.randomUUID().slice(0, 8)}`,
      folderPath,
      group: typeof body.group === 'string' && body.group.trim() ? body.group.trim() : 'custom',
      subGroup: typeof body.subGroup === 'string' && body.subGroup.trim() ? body.subGroup.trim() : 'Thư mục tự tạo',
      description: typeof body.description === 'string' ? body.description.trim() : '',
      createdAt: new Date().toISOString(),
    };

    store.customFolders.unshift(created);
    saveStore(store);
    res.status(201).json({ folder: created });
  });

  app.delete('/api/library/folders', requireAdmin, async (req: Request, res: Response) => {
    const folderPath = typeof req.query.folderPath === 'string' ? req.query.folderPath : '';
    if (!folderPath) {
      res.status(400).json({ error: 'Thiếu tên thư mục cần xóa.' });
      return;
    }

    const store = ensureStoreInitialized();
    const toDelete = store.documents.filter((d) => d.folderPath === folderPath);
    for (const doc of toDelete) {
      const filePath = resolveConfinedPath(LIBRARY_DIR, doc.storedFileName);
      if (filePath) {
        await fs.promises.unlink(filePath).catch(() => {});
      }
    }
    store.documents = store.documents.filter((d) => d.folderPath !== folderPath);
    store.customFolders = store.customFolders.filter((f) => f.folderPath !== folderPath);
    delete store.libraryExamLinks[folderPath];
    saveStore(store);
    res.json({ deletedCount: toDelete.length });
  });

  app.post('/api/library/folder-exams', requireAdmin, (req: Request, res: Response) => {
    const body = req.body as { folderPath?: string; examId?: string; examYear?: string };
    const folderPath = typeof body.folderPath === 'string' ? body.folderPath.trim() : '';
    const examId = typeof body.examId === 'string' ? body.examId.trim() : '';
    const examYear = typeof body.examYear === 'string' ? body.examYear.trim() : '';

    if (!folderPath || !examId) {
      res.status(400).json({ error: 'Thiếu thư mục hoặc đề thi online cần gán.' });
      return;
    }

    const store = ensureStoreInitialized();
    if (!store.exams.some((e) => e.id === examId)) {
      res.status(404).json({ error: 'Không tìm thấy đề thi online cần gán.' });
      return;
    }

    const current = store.libraryExamLinks[folderPath] ?? [];
    const exists = current.some(
      (item) => item.examId === examId && (item.examYear ?? '') === examYear,
    );
    const updated = exists
      ? current
      : [{ examId, ...(examYear ? { examYear } : {}) }, ...current];
    store.libraryExamLinks[folderPath] = updated;
    saveStore(store);
    res.json({ links: updated });
  });

  app.delete('/api/library/folder-exams', requireAdmin, (req: Request, res: Response) => {
    const folderPath = typeof req.query.folderPath === 'string' ? req.query.folderPath : '';
    const examId = typeof req.query.examId === 'string' ? req.query.examId : '';
    const examYear = typeof req.query.examYear === 'string' ? req.query.examYear : '';

    if (!folderPath || !examId) {
      res.status(400).json({ error: 'Thiếu thông tin đề thi cần gỡ.' });
      return;
    }

    const store = ensureStoreInitialized();
    const current = store.libraryExamLinks[folderPath] ?? [];
    const updated = current.filter(
      (item) => !(item.examId === examId && (examYear === '' || (item.examYear ?? '') === examYear)),
    );
    if (updated.length > 0) {
      store.libraryExamLinks[folderPath] = updated;
    } else {
      delete store.libraryExamLinks[folderPath];
    }
    saveStore(store);
    res.json({ links: updated });
  });

  // ---------------- NOTEBOOK (THƯ VIỆN TÀI LIỆU ĐA CẤP - ADMIN ONLY) API ----------------
  app.get('/api/notebook', requireAdmin, (_req: Request, res: Response) => {
    const store = ensureStoreInitialized();
    res.json({
      customDocs: store.notebookDocs,
      customTopics: store.notebookTopics,
      examLinks: store.notebookExamLinks,
    });
  });

  app.post('/api/notebook/topics', requireAdmin, (req: Request, res: Response) => {
    const body = req.body as Partial<NotebookTopicRecord>;
    const validGroups = new Set<NotebookGroupId>([
      'grades',
      'chuyen_cap2',
      'chuyen_cap3',
      'university',
      'olympiad_uni',
      'masters',
    ]);
    const groupRaw = typeof body.group === 'string' ? body.group.trim() : 'grades';
    const group = (validGroups.has(groupRaw as NotebookGroupId) ? groupRaw : 'grades') as NotebookGroupId;
    const sectionId = typeof body.sectionId === 'string' ? body.sectionId.trim() : '';
    const subjectId = typeof body.subjectId === 'string' ? body.subjectId.trim() : '';
    const title = typeof body.title === 'string' ? body.title.trim() : '';
    const levelLabel =
      typeof body.levelLabel === 'string' && body.levelLabel.trim()
        ? body.levelLabel.trim()
        : 'Chuyên đề tùy chỉnh';
    const courseName =
      typeof body.courseName === 'string' && body.courseName.trim()
        ? body.courseName.trim()
        : undefined;
    const summary =
      typeof body.summary === 'string' && body.summary.trim()
        ? body.summary.trim()
        : 'Chuyên đề học tập và lưu trữ tài liệu PDF/Document do người dùng thêm mới.';
    const keyPoints = Array.isArray(body.keyPoints)
      ? body.keyPoints.map((k) => String(k).trim()).filter(Boolean)
      : [];

    if (!sectionId || !subjectId || !title) {
      res.status(400).json({ error: 'Vui lòng nhập đầy đủ tên chuyên đề và chọn môn học.' });
      return;
    }

    const store = ensureStoreInitialized();
    const record: NotebookTopicRecord = {
      id: `topic-${crypto.randomUUID().slice(0, 8)}`,
      subjectId,
      sectionId,
      group,
      title,
      levelLabel,
      ...(courseName ? { courseName } : {}),
      summary,
      keyPoints,
      createdAt: new Date().toISOString(),
    };
    store.notebookTopics.unshift(record);
    saveStore(store);
    res.status(201).json({ topic: record });
  });

  app.delete('/api/notebook/topics/:id', requireAdmin, async (req: Request, res: Response) => {
    const store = ensureStoreInitialized();
    const target = store.notebookTopics.find((t) => t.id === req.params.id);
    if (!target) {
      res.status(404).json({ error: 'Không tìm thấy chuyên đề tùy chỉnh cần xóa.' });
      return;
    }

    const attachedDocs = store.notebookDocs.filter((d) => d.topicId === req.params.id);
    for (const doc of attachedDocs) {
      const filePath = resolveConfinedPath(NOTEBOOK_DIR, doc.storedFileName);
      if (filePath) {
        await fs.promises.unlink(filePath).catch(() => {});
      }
    }
    store.notebookDocs = store.notebookDocs.filter((d) => d.topicId !== req.params.id);
    store.notebookTopics = store.notebookTopics.filter((t) => t.id !== req.params.id);
    delete store.notebookExamLinks[req.params.id];
    saveStore(store);
    res.json({ ok: true });
  });

  app.post('/api/notebook/topics/:topicId/exams', requireAdmin, (req: Request, res: Response) => {
    const topicId = typeof req.params.topicId === 'string' ? req.params.topicId.trim() : '';
    const examId = typeof req.body?.examId === 'string' ? req.body.examId.trim() : '';
    if (!topicId || !examId) {
      res.status(400).json({ error: 'Thiếu mã chuyên đề hoặc mã đề thi.' });
      return;
    }

    const store = ensureStoreInitialized();
    const examExists = store.exams.some((e) => e.id === examId);
    if (!examExists) {
      res.status(404).json({ error: 'Đề thi được chọn không tồn tại trên hệ thống.' });
      return;
    }

    const current = store.notebookExamLinks[topicId] ?? [];
    if (!current.includes(examId)) {
      store.notebookExamLinks[topicId] = [...current, examId];
      saveStore(store);
    }
    res.status(201).json({ examIds: store.notebookExamLinks[topicId] });
  });

  app.delete('/api/notebook/topics/:topicId/exams/:examId', requireAdmin, (req: Request, res: Response) => {
    const topicId = typeof req.params.topicId === 'string' ? req.params.topicId.trim() : '';
    const examId = typeof req.params.examId === 'string' ? req.params.examId.trim() : '';
    const store = ensureStoreInitialized();
    const current = store.notebookExamLinks[topicId] ?? [];
    const next = current.filter((id) => id !== examId);
    if (next.length > 0) {
      store.notebookExamLinks[topicId] = next;
    } else {
      delete store.notebookExamLinks[topicId];
    }
    saveStore(store);
    res.json({ examIds: next });
  });

  app.post('/api/notebook/upload', requireAdmin, uploadTemp.array('files', 30), async (req: Request, res: Response) => {
    const files = (req.files as Express.Multer.File[]) || [];
    const topicId = typeof req.body?.topicId === 'string' ? req.body.topicId.trim() : '';
    const sectionId = typeof req.body?.sectionId === 'string' ? req.body.sectionId.trim() : '';
    const groupRaw = typeof req.body?.group === 'string' ? req.body.group.trim() : 'grades';
    const validGroups = new Set<NotebookGroupId>([
      'grades',
      'chuyen_cap2',
      'chuyen_cap3',
      'university',
      'olympiad_uni',
      'masters',
    ]);
    const group = (validGroups.has(groupRaw as NotebookGroupId) ? groupRaw : 'grades') as NotebookGroupId;
    const topicTitle =
      typeof req.body?.topicTitle === 'string' && req.body.topicTitle.trim()
        ? req.body.topicTitle.trim()
        : 'Chuyên đề học tập';
    const customSummary =
      typeof req.body?.summary === 'string' && req.body.summary.trim()
        ? req.body.summary.trim()
        : `Tài liệu PDF/Document được gán trực tiếp vào chuyên đề "${topicTitle}".`;

    if (!sectionId || files.length === 0) {
      for (const f of files) await fs.promises.unlink(f.path).catch(() => {});
      res.status(400).json({ error: 'Vui lòng chọn chuyên đề và ít nhất 1 tệp PDF hoặc Document.' });
      return;
    }

    const store = ensureStoreInitialized();
    const added: NotebookDocRecord[] = [];
    const skipped: string[] = [];

    try {
      for (const file of files) {
        const originalName = Buffer.from(file.originalname || 'tai-lieu.pdf', 'latin1').toString('utf8');
        const ext = getExt(originalName);
        if (!isSupportedDocExt(ext)) {
          skipped.push(originalName);
          await fs.promises.unlink(file.path).catch(() => {});
          continue;
        }

        const docId = `nb-${crypto.randomUUID().slice(0, 8)}`;
        const storedFileName = `${docId}${ext}`;
        await fs.promises.copyFile(file.path, path.join(NOTEBOOK_DIR, storedFileName));
        await fs.promises.unlink(file.path).catch(() => {});

        const baseTitle = path.basename(originalName, ext).replace(/[_-]+/g, ' ');
        const record: NotebookDocRecord = {
          id: docId,
          topicId: topicId || sectionId,
          sectionId,
          group,
          title: baseTitle || originalName,
          fileName: path.basename(originalName),
          fileType: ext === '.pdf' ? 'pdf' : 'doc',
          extension: ext,
          mimeType: MIME_BY_EXT[ext] || file.mimetype || 'application/octet-stream',
          sizeBytes: file.size,
          summary: customSummary,
          keyPoints: [`Gán vào chuyên đề: ${topicTitle}`, `Định dạng: ${ext.toUpperCase()}`],
          storedFileName,
          createdAt: new Date().toISOString(),
        };
        store.notebookDocs.unshift(record);
        added.push(record);
      }

      saveStore(store);
      res.status(201).json({ added, skipped });
    } catch (err) {
      for (const f of files) await fs.promises.unlink(f.path).catch(() => {});
      const msg = err instanceof Error ? err.message : 'Lỗi khi lưu tệp tài liệu vào Thư viện tài liệu.';
      res.status(500).json({ error: msg });
    }
  });

  app.get('/api/notebook/files/:id', requireAdmin, (req: Request, res: Response) => {
    const store = ensureStoreInitialized();
    const doc = store.notebookDocs.find((d) => d.id === req.params.id);
    if (!doc) {
      res.status(404).json({ error: 'Không tìm thấy tệp tài liệu trong Thư viện tài liệu.' });
      return;
    }

    const filePath = resolveConfinedPath(NOTEBOOK_DIR, doc.storedFileName);
    if (!filePath || !fs.existsSync(filePath)) {
      res.status(404).json({ error: 'Tệp tài liệu không còn tồn tại trên máy chủ.' });
      return;
    }

    const isDownload = req.query.download === '1';
    res.setHeader('Content-Type', doc.mimeType || MIME_BY_EXT[doc.extension] || 'application/octet-stream');
    const encodedName = encodeURIComponent(doc.fileName);
    res.setHeader(
      'Content-Disposition',
      `${isDownload ? 'attachment' : 'inline'}; filename*=UTF-8''${encodedName}`,
    );
    fs.createReadStream(filePath).pipe(res);
  });

  app.delete('/api/notebook/files/:id', requireAdmin, async (req: Request, res: Response) => {
    const store = ensureStoreInitialized();
    const target = store.notebookDocs.find((d) => d.id === req.params.id);
    if (!target) {
      res.status(404).json({ error: 'Không tìm thấy tệp tài liệu cần xóa.' });
      return;
    }

    const filePath = resolveConfinedPath(NOTEBOOK_DIR, target.storedFileName);
    if (filePath) {
      await fs.promises.unlink(filePath).catch(() => {});
    }
    store.notebookDocs = store.notebookDocs.filter((d) => d.id !== req.params.id);
    saveStore(store);
    res.json({ ok: true });
  });

  app.get('/api/notebook/catalog-pdf/:id', requireAdmin, (req: Request, res: Response) => {
    const title =
      typeof req.query.title === 'string' && req.query.title.trim()
        ? req.query.title.trim()
        : `Thu vien tai lieu PDF (${req.params.id})`;
    const section =
      typeof req.query.section === 'string' && req.query.section.trim()
        ? req.query.section.trim()
        : 'FolioNote';
    const topic =
      typeof req.query.topic === 'string' && req.query.topic.trim()
        ? req.query.topic.trim()
        : 'Chuyen de hoc tap';
    const summary =
      typeof req.query.summary === 'string' && req.query.summary.trim()
        ? req.query.summary.trim()
        : '';
    const keyPointsRaw =
      typeof req.query.keyPoints === 'string'
        ? req.query.keyPoints.split('|').map((s) => s.trim()).filter(Boolean)
        : [];
    const fileName =
      typeof req.query.fileName === 'string' && req.query.fileName.trim()
        ? req.query.fileName.trim()
        : `${req.params.id}.pdf`;

    const lines: string[] = [
      `Phan khu: ${section}`,
      `Chuyen de: ${topic}`,
      ...(summary ? [`Tom tat: ${summary}`] : []),
      '----------------------------------------------------------------------',
      'Kien thuc trong tam & Noi dung on tap:',
      ...keyPointsRaw.map((t, idx) => `${idx + 1}. ${t}`),
      '----------------------------------------------------------------------',
      'Tai lieu PDF duoc tao tu dong trong Thu vien tai lieu FolioNote.',
    ];

    const pdfBuf = createMinimalValidPdf(title, lines);
    const isDownload = req.query.download === '1';
    const encodedName = encodeURIComponent(fileName);
    res.setHeader('Content-Type', 'application/pdf');
    res.setHeader(
      'Content-Disposition',
      `${isDownload ? 'attachment' : 'inline'}; filename*=UTF-8''${encodedName}`,
    );
    res.send(pdfBuf);
  });

  app.get('/api/notebook/catalog-doc/:id', requireAdmin, (req: Request, res: Response) => {
    const title =
      typeof req.query.title === 'string' && req.query.title.trim()
        ? req.query.title.trim()
        : `Đề cương ôn tập (${req.params.id})`;
    const section =
      typeof req.query.section === 'string' && req.query.section.trim()
        ? req.query.section.trim()
        : 'FolioNote';
    const topic =
      typeof req.query.topic === 'string' && req.query.topic.trim()
        ? req.query.topic.trim()
        : 'Chuyên đề học tập';
    const summary =
      typeof req.query.summary === 'string' && req.query.summary.trim()
        ? req.query.summary.trim()
        : '';
    const keyPointsRaw =
      typeof req.query.keyPoints === 'string'
        ? req.query.keyPoints.split('|').map((s) => s.trim()).filter(Boolean)
        : [];
    const fileName =
      typeof req.query.fileName === 'string' && req.query.fileName.trim()
        ? req.query.fileName.trim()
        : `${req.params.id}.txt`;

    const content = [
      '========================================================================',
      `TÀI LIỆU DOCUMENT HỆ THỐNG · FOLIONOTE`,
      '========================================================================',
      `Tiêu đề     : ${title}`,
      `Phân khu    : ${section}`,
      `Chuyên đề   : ${topic}`,
      '',
      'I. TỔNG QUAN NỘI DUNG:',
      summary || 'Hệ thống hóa lý thuyết trọng tâm và bài tập rèn luyện theo chuyên đề.',
      '',
      'II. CÁC MỤC KIẾN THỨC TRỌNG TÂM:',
      ...keyPointsRaw.map((item, idx) => `  ${idx + 1}. ${item}`),
      '',
      'III. GỢI Ý GHI CHÚ & LUYỆN ĐỀ:',
      '  - Bạn có thể tải thêm file PDF, Word (.docx), Slide (.pptx) riêng vào chuyên đề này.',
      '  - Gán đề thi trực tiếp từ mục Đề thi để kiểm tra kiến thức ngay sau khi đọc.',
      '========================================================================',
    ].join('\n');

    const isDownload = req.query.download === '1';
    const encodedName = encodeURIComponent(fileName);
    res.setHeader('Content-Type', 'text/plain; charset=utf-8');
    res.setHeader(
      'Content-Disposition',
      `${isDownload ? 'attachment' : 'inline'}; filename*=UTF-8''${encodedName}`,
    );
    res.send(content);
  });

  app.use((err: Error & { code?: string }, _req: Request, res: Response, next: NextFunction) => {
    if (err?.code === 'LIMIT_FILE_SIZE') {
      res.status(413).json({ error: 'Tệp vượt quá giới hạn dung lượng 50 MB mỗi tệp.' });
      return;
    }
    next(err);
  });

  if (!isProduction) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('/{*splat}', (_req: Request, res: Response) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`FolioNote server listening on http://0.0.0.0:${PORT}`);
  });
}

createApp().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
