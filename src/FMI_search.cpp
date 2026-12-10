/*************************************************************************************
                           The MIT License

   BWA-MEM2  (Sequence alignment using Burrows-Wheeler Transform),
   Copyright (C) 2019  Intel Corporation, Heng Li.

   Permission is hereby granted, free of charge, to any person obtaining
   a copy of this software and associated documentation files (the
   "Software"), to deal in the Software without restriction, including
   without limitation the rights to use, copy, modify, merge, publish,
   distribute, sublicense, and/or sell copies of the Software, and to
   permit persons to whom the Software is furnished to do so, subject to
   the following conditions:

   The above copyright notice and this permission notice shall be
   included in all copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
   EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
   MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
   NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS
   BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN
   ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
   CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
   SOFTWARE.

Authors: Sanchit Misra <sanchit.misra@intel.com>; Vasimuddin Md <vasimuddin.md@intel.com>;
*****************************************************************************************/

#include <stdio.h>
#include "sais.h"
#include "FMI_search.h"
#include "memcpy_bwamem.h"
#include "profiling.h"
#ifdef KUNPENG_ARM64
#include <arm_neon.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif
#include "safe_str_lib.h"
#ifdef __cplusplus
}
#endif

FMI_search::FMI_search(const char *fname)
{
    fprintf(stderr, "* Entering FMI_search\n");
    //strcpy(file_name, fname);
    strcpy_s(file_name, PATH_MAX, fname);
    reference_seq_len = 0;
    sentinel_index = 0;
    index_alloc = 0;
    sa_ls_word = NULL;
    sa_ms_byte = NULL;
    cp_occ = NULL;
    one_hot_mask_array = NULL;
}

FMI_search::~FMI_search()
{
    if(sa_ms_byte)
        _mm_free(sa_ms_byte);
    if(sa_ls_word)
        _mm_free(sa_ls_word);
    if(cp_occ)
        _mm_free(cp_occ);
    if(one_hot_mask_array)
        _mm_free(one_hot_mask_array);
}

int64_t FMI_search::pac_seq_len(const char *fn_pac)
{
	FILE *fp;
	int64_t pac_len;
	uint8_t c;
	fp = xopen(fn_pac, "rb");
	err_fseek(fp, -1, SEEK_END);
	pac_len = err_ftell(fp);
	err_fread_noeof(&c, 1, 1, fp);
	err_fclose(fp);
	return (pac_len - 1) * 4 + (int)c;
}

void FMI_search::pac2nt(const char *fn_pac, std::string &reference_seq)
{
	uint8_t *buf2;
	int64_t i, pac_size, seq_len;
	FILE *fp;

	// initialization
	seq_len = pac_seq_len(fn_pac);
    assert(seq_len > 0);
    assert(seq_len <= 0x7fffffffffL);
	fp = xopen(fn_pac, "rb");

	// prepare sequence
	pac_size = (seq_len>>2) + ((seq_len&3) == 0? 0 : 1);
	buf2 = (uint8_t*)calloc(pac_size, 1);
    assert(buf2 != NULL);
	err_fread_noeof(buf2, 1, pac_size, fp);
	err_fclose(fp);
	for (i = 0; i < seq_len; ++i) {
		int nt = buf2[i>>2] >> ((3 - (i&3)) << 1) & 3;
        switch(nt)
        {
            case 0:
                reference_seq += "A";
            break;
            case 1:
                reference_seq += "C";
            break;
            case 2:
                reference_seq += "G";
            break;
            case 3:
                reference_seq += "T";
            break;
            default:
                fprintf(stderr, "ERROR! Value of nt is not in 0,1,2,3!");
                exit(EXIT_FAILURE);
        }
	}
    for(i = seq_len - 1; i >= 0; i--)
    {
        char c = reference_seq[i];
        switch(c)
        {
            case 'A':
                reference_seq += "T";
            break;
            case 'C':
                reference_seq += "G";
            break;
            case 'G':
                reference_seq += "C";
            break;
            case 'T':
                reference_seq += "A";
            break;
        }
    }
	free(buf2);
}

int FMI_search::build_fm_index(const char *ref_file_name, char *binary_seq, int64_t ref_seq_len, int64_t *sa_bwt, int64_t *count) {
    printf("ref_seq_len = %ld\n", ref_seq_len);
    fflush(stdout);

    char outname[PATH_MAX];

    strcpy_s(outname, PATH_MAX, ref_file_name);
    strcat_s(outname, PATH_MAX, CP_FILENAME_SUFFIX);
    //sprintf(outname, "%s.bwt.2bit.%d", ref_file_name, CP_BLOCK_SIZE);

    std::fstream outstream (outname, std::ios::out | std::ios::binary);
    outstream.seekg(0);	

    printf("count = %ld, %ld, %ld, %ld, %ld\n", count[0], count[1], count[2], count[3], count[4]);
    fflush(stdout);

    uint8_t *bwt;

    ref_seq_len++;
    outstream.write((char *)(&ref_seq_len), 1 * sizeof(int64_t));
    outstream.write((char*)count, 5 * sizeof(int64_t));

    int64_t i;
    int64_t ref_seq_len_aligned = ((ref_seq_len + CP_BLOCK_SIZE - 1) / CP_BLOCK_SIZE) * CP_BLOCK_SIZE;
    int64_t size = ref_seq_len_aligned * sizeof(uint8_t);
    bwt = (uint8_t *)_mm_malloc(size, 64);
    assert_not_null(bwt, size, index_alloc);

    int64_t sentinel_index = -1;
    for(i=0; i< ref_seq_len; i++)
    {
        if(sa_bwt[i] == 0)
        {
            bwt[i] = 4;
            printf("BWT[%ld] = 4\n", i);
            sentinel_index = i;
        }
        else
        {
            char c = binary_seq[sa_bwt[i]-1];
            switch(c)
            {
                case 0: bwt[i] = 0;
                          break;
                case 1: bwt[i] = 1;
                          break;
                case 2: bwt[i] = 2;
                          break;
                case 3: bwt[i] = 3;
                          break;
                default:
                        fprintf(stderr, "ERROR! i = %ld, c = %c\n", i, c);
                        exit(EXIT_FAILURE);
            }
        }
    }
    for(i = ref_seq_len; i < ref_seq_len_aligned; i++)
        bwt[i] = DUMMY_CHAR;


    printf("CP_SHIFT = %d, CP_MASK = %d\n", CP_SHIFT, CP_MASK);
    printf("sizeof CP_OCC = %ld\n", sizeof(CP_OCC));
    fflush(stdout);
    // create checkpointed occ
    int64_t cp_occ_size = (ref_seq_len >> CP_SHIFT) + 1;
    CP_OCC *cp_occ = NULL;

    size = cp_occ_size * sizeof(CP_OCC);
    cp_occ = (CP_OCC *)_mm_malloc(size, 64);
    assert_not_null(cp_occ, size, index_alloc);
    memset(cp_occ, 0, cp_occ_size * sizeof(CP_OCC));
    int64_t cp_count[16];

    memset(cp_count, 0, 16 * sizeof(int64_t));
    for(i = 0; i < ref_seq_len; i++)
    {
        if((i & CP_MASK) == 0)
        {
            CP_OCC cpo;
            cpo.cp_count[0] = cp_count[0];
            cpo.cp_count[1] = cp_count[1];
            cpo.cp_count[2] = cp_count[2];
            cpo.cp_count[3] = cp_count[3];

			int32_t j;
            cpo.one_hot_bwt_str[0] = 0;
            cpo.one_hot_bwt_str[1] = 0;
            cpo.one_hot_bwt_str[2] = 0;
            cpo.one_hot_bwt_str[3] = 0;

			for(j = 0; j < CP_BLOCK_SIZE; j++)
			{
                cpo.one_hot_bwt_str[0] = cpo.one_hot_bwt_str[0] << 1;
                cpo.one_hot_bwt_str[1] = cpo.one_hot_bwt_str[1] << 1;
                cpo.one_hot_bwt_str[2] = cpo.one_hot_bwt_str[2] << 1;
                cpo.one_hot_bwt_str[3] = cpo.one_hot_bwt_str[3] << 1;
				uint8_t c = bwt[i + j];
                //printf("c = %d\n", c);
                if(c < 4)
                {
                    cpo.one_hot_bwt_str[c] += 1;
                }
			}

            cp_occ[i >> CP_SHIFT] = cpo;
        }
        cp_count[bwt[i]]++;
    }
    outstream.write((char*)cp_occ, cp_occ_size * sizeof(CP_OCC));
    _mm_free(cp_occ);
    _mm_free(bwt);

    #if SA_COMPRESSION  

    size = ((ref_seq_len >> SA_COMPX)+ 1)  * sizeof(uint32_t);
    uint32_t *sa_ls_word = (uint32_t *)_mm_malloc(size, 64);
    assert_not_null(sa_ls_word, size, index_alloc);
    size = ((ref_seq_len >> SA_COMPX) + 1) * sizeof(int8_t);
    int8_t *sa_ms_byte = (int8_t *)_mm_malloc(size, 64);
    assert_not_null(sa_ms_byte, size, index_alloc);
    int64_t pos = 0;
    for(i = 0; i < ref_seq_len; i++)
    {
        if ((i & SA_COMPX_MASK) == 0)
        {
            sa_ls_word[pos] = sa_bwt[i] & 0xffffffff;
            sa_ms_byte[pos] = (sa_bwt[i] >> 32) & 0xff;
            pos++;
        }
    }
    fprintf(stderr, "pos: %d, ref_seq_len__: %ld\n", pos, ref_seq_len >> SA_COMPX);
    outstream.write((char*)sa_ms_byte, ((ref_seq_len >> SA_COMPX) + 1) * sizeof(int8_t));
    outstream.write((char*)sa_ls_word, ((ref_seq_len >> SA_COMPX) + 1) * sizeof(uint32_t));
    
    #else
    
    size = ref_seq_len * sizeof(uint32_t);
    uint32_t *sa_ls_word = (uint32_t *)_mm_malloc(size, 64);
    assert_not_null(sa_ls_word, size, index_alloc);
    size = ref_seq_len * sizeof(int8_t);
    int8_t *sa_ms_byte = (int8_t *)_mm_malloc(size, 64);
    assert_not_null(sa_ms_byte, size, index_alloc);
    for(i = 0; i < ref_seq_len; i++)
    {
        sa_ls_word[i] = sa_bwt[i] & 0xffffffff;
        sa_ms_byte[i] = (sa_bwt[i] >> 32) & 0xff;
    }
    outstream.write((char*)sa_ms_byte, ref_seq_len * sizeof(int8_t));
    outstream.write((char*)sa_ls_word, ref_seq_len * sizeof(uint32_t));
    
    #endif

    outstream.write((char *)(&sentinel_index), 1 * sizeof(int64_t));
    outstream.close();
    printf("max_occ_ind = %ld\n", i >> CP_SHIFT);    
    fflush(stdout);

    _mm_free(sa_ms_byte);
    _mm_free(sa_ls_word);
    return 0;
}

int FMI_search::build_index() {

    char *prefix = file_name;
    uint64_t startTick;
    startTick = __rdtsc();
    index_alloc = 0;

    std::string reference_seq;
    char pac_file_name[PATH_MAX];
    strcpy_s(pac_file_name, PATH_MAX, prefix);
    strcat_s(pac_file_name, PATH_MAX, ".pac");
    //sprintf(pac_file_name, "%s.pac", prefix);
    pac2nt(pac_file_name, reference_seq);
	int64_t pac_len = reference_seq.length();
    int status;
    int64_t size = pac_len * sizeof(char);
    char *binary_ref_seq = (char *)_mm_malloc(size, 64);
    index_alloc += size;
    assert_not_null(binary_ref_seq, size, index_alloc);
    char binary_ref_name[PATH_MAX];
    strcpy_s(binary_ref_name, PATH_MAX, prefix);
    strcat_s(binary_ref_name, PATH_MAX, ".0123");
    //sprintf(binary_ref_name, "%s.0123", prefix);
    std::fstream binary_ref_stream (binary_ref_name, std::ios::out | std::ios::binary);
    binary_ref_stream.seekg(0);
    fprintf(stderr, "init ticks = %llu\n", __rdtsc() - startTick);
    startTick = __rdtsc();
    int64_t i, count[16];
	memset(count, 0, sizeof(int64_t) * 16);
    for(i = 0; i < pac_len; i++)
    {
        switch(reference_seq[i])
        {
            case 'A':
            binary_ref_seq[i] = 0, ++count[0];
            break;
            case 'C':
            binary_ref_seq[i] = 1, ++count[1];
            break;
            case 'G':
            binary_ref_seq[i] = 2, ++count[2];
            break;
            case 'T':
            binary_ref_seq[i] = 3, ++count[3];
            break;
            default:
            binary_ref_seq[i] = 4;

        }
    }
    count[4]=count[0]+count[1]+count[2]+count[3];
    count[3]=count[0]+count[1]+count[2];
    count[2]=count[0]+count[1];
    count[1]=count[0];
    count[0]=0;
    fprintf(stderr, "ref seq len = %ld\n", pac_len);
    binary_ref_stream.write(binary_ref_seq, pac_len * sizeof(char));
    fprintf(stderr, "binary seq ticks = %llu\n", __rdtsc() - startTick);
    startTick = __rdtsc();

    size = (pac_len + 2) * sizeof(int64_t);
    int64_t *suffix_array=(int64_t *)_mm_malloc(size, 64);
    index_alloc += size;
    assert_not_null(suffix_array, size, index_alloc);
    startTick = __rdtsc();
	//status = saisxx<const char *, int64_t *, int64_t>(reference_seq.c_str(), suffix_array + 1, pac_len, 4);
	status = saisxx(reference_seq.c_str(), suffix_array + 1, pac_len);
	suffix_array[0] = pac_len;
    fprintf(stderr, "build suffix-array ticks = %llu\n", __rdtsc() - startTick);
    startTick = __rdtsc();

	build_fm_index(prefix, binary_ref_seq, pac_len, suffix_array, count);
    fprintf(stderr, "build fm-index ticks = %llu\n", __rdtsc() - startTick);
    _mm_free(binary_ref_seq);
    _mm_free(suffix_array);
    return 0;
}

void FMI_search::load_index()
{
    one_hot_mask_array = (uint64_t *)_mm_malloc(64 * sizeof(uint64_t), 64);
    one_hot_mask_array[0] = 0;
    uint64_t base = 0x8000000000000000L;
    one_hot_mask_array[1] = base;
    int64_t i = 0;
    for(i = 2; i < 64; i++)
    {
        one_hot_mask_array[i] = (one_hot_mask_array[i - 1] >> 1) | base;
    }

    char *ref_file_name = file_name;
    //beCalls = 0;
    char cp_file_name[PATH_MAX];
    strcpy_s(cp_file_name, PATH_MAX, ref_file_name);
    strcat_s(cp_file_name, PATH_MAX, CP_FILENAME_SUFFIX);

    // Read the BWT and FM index of the reference sequence
    FILE *cpstream = NULL;
    cpstream = fopen(cp_file_name,"rb");
    if (cpstream == NULL)
    {
        fprintf(stderr, "ERROR! Unable to open the file: %s\n", cp_file_name);
        exit(EXIT_FAILURE);
    }
    else
    {
        fprintf(stderr, "* Index file found. Loading index from %s\n", cp_file_name);
    }

    err_fread_noeof(&reference_seq_len, sizeof(int64_t), 1, cpstream);
    assert(reference_seq_len > 0);
    assert(reference_seq_len <= 0x7fffffffffL);

    fprintf(stderr, "* Reference seq len for bi-index = %ld\n", reference_seq_len);

    // create checkpointed occ
    int64_t cp_occ_size = (reference_seq_len >> CP_SHIFT) + 1;
    cp_occ = NULL;

    err_fread_noeof(&count[0], sizeof(int64_t), 5, cpstream);
    if ((cp_occ = (CP_OCC *)_mm_malloc(cp_occ_size * sizeof(CP_OCC), 64)) == NULL) {
        fprintf(stderr, "ERROR! unable to allocated cp_occ memory\n");
        exit(EXIT_FAILURE);
    }

    err_fread_noeof(cp_occ, sizeof(CP_OCC), cp_occ_size, cpstream);
    int64_t ii = 0;
    for(ii = 0; ii < 5; ii++)// update read count structure
    {
        count[ii] = count[ii] + 1;
    }

    #if SA_COMPRESSION

    int64_t reference_seq_len_ = (reference_seq_len >> SA_COMPX) + 1;
    sa_ms_byte = (int8_t *)_mm_malloc(reference_seq_len_ * sizeof(int8_t), 64);
    sa_ls_word = (uint32_t *)_mm_malloc(reference_seq_len_ * sizeof(uint32_t), 64);
    err_fread_noeof(sa_ms_byte, sizeof(int8_t), reference_seq_len_, cpstream);
    err_fread_noeof(sa_ls_word, sizeof(uint32_t), reference_seq_len_, cpstream);
    
    #else
    
    sa_ms_byte = (int8_t *)_mm_malloc(reference_seq_len * sizeof(int8_t), 64);
    sa_ls_word = (uint32_t *)_mm_malloc(reference_seq_len * sizeof(uint32_t), 64);
    err_fread_noeof(sa_ms_byte, sizeof(int8_t), reference_seq_len, cpstream);
    err_fread_noeof(sa_ls_word, sizeof(uint32_t), reference_seq_len, cpstream);

    #endif

    sentinel_index = -1;
    #if SA_COMPRESSION
    err_fread_noeof(&sentinel_index, sizeof(int64_t), 1, cpstream);
    fprintf(stderr, "* sentinel-index: %ld\n", sentinel_index);
    #endif
    fclose(cpstream);

    int64_t x;
    #if !SA_COMPRESSION
    for(x = 0; x < reference_seq_len; x++)
    {
        // fprintf(stderr, "x: %ld\n", x);
        #if SA_COMPRESSION
        if(get_sa_entry_compressed(x) == 0) {
            sentinel_index = x;
            break;
        }
        #else
        if(get_sa_entry(x) == 0) {
            sentinel_index = x;
            break;
        }
        #endif
    }
    fprintf(stderr, "\nsentinel_index: %ld\n", x);    
    #endif

    fprintf(stderr, "* Count:\n");
    for(x = 0; x < 5; x++)
    {
        fprintf(stderr, "%ld,\t%lu\n", x, (unsigned long)count[x]);
    }
    fprintf(stderr, "\n");  

    fprintf(stderr, "* Reading other elements of the index from files %s\n",
            ref_file_name);
    bwa_idx_load_ele(ref_file_name, BWA_IDX_ALL);

    fprintf(stderr, "* Done reading Index!!\n");
}

void FMI_search::getSMEMsOnePosOneThread(uint8_t *enc_qdb,
                                         int16_t *query_pos_array,
                                         int32_t *min_intv_array,
                                         int32_t *rid_array,
                                         int32_t numReads,
                                         int32_t batch_size,
                                         const bseq1_t *seq_,
                                         int32_t *query_cum_len_ar,
                                         int32_t max_readlength,
                                         int32_t minSeedLen,
                                         SMEM *matchArray,
                                         int64_t *__numTotalSmem)
{
    int64_t numTotalSmem = *__numTotalSmem;

    // 预分配BATCH_FWD_SIZE个read的prevArray内存，避免每read单独malloc/free
    SMEM *batchPrevMem = (SMEM *)_mm_malloc(BATCH_FWD_SIZE * max_readlength * sizeof(SMEM), 64);

    uint32_t i;
    // 以BATCH_FWD_SIZE为一组处理reads，实现前向扩展的循环翻转
    for(i = 0; i < numReads; i += BATCH_FWD_SIZE)
    {
        uint32_t batchSize = BATCH_FWD_SIZE;
        if((i + batchSize) > numReads)
            batchSize = numReads - i;

        BatchFwdState bstate[BATCH_FWD_SIZE];

        // Phase A: 初始化 — 确定每个read的起始状态
        for(uint32_t b = 0; b < batchSize; b++)
        {
            uint32_t ri = i + b;
            int x = query_pos_array[ri];
            int32_t rid = rid_array[ri];
            int readlength = seq_[rid].l_seq;
            int offset = query_cum_len_ar[rid];
            uint8_t a = enc_qdb[offset + x];

            bstate[b].rid = rid;
            bstate[b].x = x;
            bstate[b].next_x = x + 1;
            bstate[b].offset = offset;
            bstate[b].readlength = readlength;
            bstate[b].numPrev = 0;
            bstate[b].min_intv = min_intv_array[ri];
            bstate[b].matchIdx = ri;
            bstate[b].prevArray = batchPrevMem + b * max_readlength;

            if(a < 4)
            {
                bstate[b].eligible = 1;
                bstate[b].done = 0;
                bstate[b].smem.rid = rid;
                bstate[b].smem.m = x;
                bstate[b].smem.n = x;
                bstate[b].smem.k = count[a];
                bstate[b].smem.l = count[3 - a];
                bstate[b].smem.s = count[a+1] - count[a];
                bstate[b].j = x + 1;
            }
            else
            {
                bstate[b].eligible = 0;
                bstate[b].done = 1;
            }
        }
        // 未使用的slot初始化为done
        for(uint32_t b = batchSize; b < BATCH_FWD_SIZE; b++)
        {
            bstate[b].eligible = 0;
            bstate[b].done = 1;
        }

        // Phase B: 前向扩展循环翻转 — 所有活跃read在每个前向步骤同步推进
        // 采用两趟结构：先prefetch pass发出预取，再compute pass执行计算
        // 这样prefetch距离≈一个backwardExt调用的时间，有效隐藏DRAM延迟
        int numActive = 0;
        for(uint32_t b = 0; b < BATCH_FWD_SIZE; b++)
            if(bstate[b].eligible && !bstate[b].done) numActive++;

        while(numActive > 0)
        {
#ifdef ENABLE_PREFETCH
            // Prefetch pass: 为所有活跃read的下一步计算预取cp_occ
            for(uint32_t b = 0; b < BATCH_FWD_SIZE; b++)
            {
                if(!bstate[b].eligible || bstate[b].done) continue;

                _mm_prefetch((const char *)(&cp_occ[(bstate[b].smem.k) >> CP_SHIFT]), _MM_HINT_T0);
                _mm_prefetch((const char *)(&cp_occ[(bstate[b].smem.l) >> CP_SHIFT]), _MM_HINT_T0);
            }
#endif
            // Compute pass: 每个活跃read前向扩展一步
            for(uint32_t b = 0; b < BATCH_FWD_SIZE; b++)
            {
                if(!bstate[b].eligible || bstate[b].done) continue;

                if(bstate[b].j >= bstate[b].readlength)
                {
                    bstate[b].done = 1;
                    numActive--;
                    continue;
                }

                uint8_t a = enc_qdb[bstate[b].offset + bstate[b].j];
                bstate[b].next_x = bstate[b].j + 1;

                if(a >= 4)
                {
                    bstate[b].done = 1;
                    numActive--;
                    continue;
                }

                SMEM smem_ = bstate[b].smem;
                // 前向扩展 = 对反向互补BWT做后向扩展
                smem_.k = bstate[b].smem.l;
                smem_.l = bstate[b].smem.k;
                SMEM newSmem_ = backwardExt_single(smem_, 3 - a);
                SMEM newSmem = newSmem_;
                newSmem.k = newSmem_.l;
                newSmem.l = newSmem_.k;
                newSmem.n = bstate[b].j;

                int32_t s_neq_mask = newSmem.s != bstate[b].smem.s;

                bstate[b].prevArray[bstate[b].numPrev] = bstate[b].smem;
                bstate[b].numPrev += s_neq_mask;

                if(newSmem.s < bstate[b].min_intv)
                {
                    bstate[b].next_x = bstate[b].j;
                    bstate[b].done = 1;
                    numActive--;
                    continue;
                }

                bstate[b].smem = newSmem;
                bstate[b].j++;
            }
        }

        // Phase C: 反向扩展 — 8路循环翻转，利用前向warm的cp_occ cache
        // 与前向循环翻转类似：prefetch pass + compute pass
        // 关键：用_mm_prefetch T0而非PRFM，因为T0只是hint，
        // cache line已在L2则空操作，不会驱逐前向warm的数据
        {
            // 初始化后向扩展状态
            for(uint32_t b = 0; b < batchSize; b++)
            {
                if(!bstate[b].eligible)
                {
                    bstate[b].bwd_done = 1;
                    continue;
                }
                bstate[b].bwd_j = bstate[b].x - 1;
                bstate[b].bwd_done = 0;
                bstate[b].bwd_numPrev = bstate[b].numPrev;
                if(bstate[b].smem.s >= bstate[b].min_intv)
                {
                    bstate[b].prevArray[bstate[b].bwd_numPrev] = bstate[b].smem;
                    bstate[b].bwd_numPrev++;
                }
                // reverse prevArray
                for(int p = 0; p < (bstate[b].bwd_numPrev / 2); p++)
                {
                    SMEM temp = bstate[b].prevArray[p];
                    bstate[b].prevArray[p] = bstate[b].prevArray[bstate[b].bwd_numPrev - p - 1];
                    bstate[b].prevArray[bstate[b].bwd_numPrev - p - 1] = temp;
                }
                if(bstate[b].bwd_numPrev == 0 || bstate[b].bwd_j < 0)
                {
                    if(bstate[b].bwd_numPrev != 0 &&
                       (bstate[b].prevArray[0].n - bstate[b].prevArray[0].m + 1) >= minSeedLen)
                        matchArray[numTotalSmem++] = bstate[b].prevArray[0];
                    bstate[b].bwd_done = 1;
                }
            }
            // fill unused slots
            for(uint32_t b = batchSize; b < BATCH_FWD_SIZE; b++)
                bstate[b].bwd_done = 1;

            // 循环翻转后向扩展
            int numBwdActive = 0;
            for(uint32_t b = 0; b < BATCH_FWD_SIZE; b++)
                if(!bstate[b].bwd_done) numBwdActive++;

            while(numBwdActive > 0)
            {
                // Prefetch pass: 为所有活跃read预取下一步的cp_occ
                for(uint32_t b = 0; b < BATCH_FWD_SIZE; b++)
                {
                    if(bstate[b].bwd_done) continue;
                    if(bstate[b].bwd_j < 0) continue;
                    uint8_t a = enc_qdb[bstate[b].offset + bstate[b].bwd_j];
                    if(a > 3) continue;
                    // 预取所有prev SMEM的cp_occ
                    for(int p = 0; p < bstate[b].bwd_numPrev; p++)
                    {
                        _mm_prefetch((const char *)(&cp_occ[(bstate[b].prevArray[p].k) >> CP_SHIFT]), _MM_HINT_T0);
                        _mm_prefetch((const char *)(&cp_occ[(bstate[b].prevArray[p].k + bstate[b].prevArray[p].s) >> CP_SHIFT]), _MM_HINT_T0);
                    }
                }

                // Compute pass: 每个活跃read执行一步后向扩展
                for(uint32_t b = 0; b < BATCH_FWD_SIZE; b++)
                {
                    if(bstate[b].bwd_done) continue;

                    if(bstate[b].bwd_j < 0)
                    {
                        bstate[b].bwd_done = 1;
                        numBwdActive--;
                        continue;
                    }

                    uint8_t a = enc_qdb[bstate[b].offset + bstate[b].bwd_j];

                    if(a > 3)
                    {
                        if(bstate[b].bwd_numPrev != 0 &&
                           (bstate[b].prevArray[0].n - bstate[b].prevArray[0].m + 1) >= minSeedLen)
                            matchArray[numTotalSmem++] = bstate[b].prevArray[0];
                        bstate[b].bwd_done = 1;
                        numBwdActive--;
                        continue;
                    }

                    int numCurr = 0;
                    int curr_s = -1;
                    int p;

                    for(p = 0; p < bstate[b].bwd_numPrev; p++)
                    {
                        SMEM smem = bstate[b].prevArray[p];
                        SMEM newSmem = backwardExt_single(smem, a);
                        newSmem.m = bstate[b].bwd_j;

                        if((newSmem.s < bstate[b].min_intv) && ((smem.n - smem.m + 1) >= minSeedLen))
                        {
                            matchArray[numTotalSmem++] = smem;
                            break;
                        }
                        if((newSmem.s >= bstate[b].min_intv) && (newSmem.s != curr_s))
                        {
                            curr_s = newSmem.s;
                            bstate[b].prevArray[numCurr++] = newSmem;
#ifdef ENABLE_PREFETCH
                            _mm_prefetch((const char *)(&cp_occ[(newSmem.k) >> CP_SHIFT]), _MM_HINT_T0);
                            _mm_prefetch((const char *)(&cp_occ[(newSmem.k + newSmem.s) >> CP_SHIFT]), _MM_HINT_T0);
#endif
                            break;
                        }
                    }
                    p++;
                    for(; p < bstate[b].bwd_numPrev; p++)
                    {
                        SMEM smem = bstate[b].prevArray[p];
                        SMEM newSmem = backwardExt_single(smem, a);
                        newSmem.m = bstate[b].bwd_j;

                        if((newSmem.s >= bstate[b].min_intv) && (newSmem.s != curr_s))
                        {
                            curr_s = newSmem.s;
                            bstate[b].prevArray[numCurr++] = newSmem;
#ifdef ENABLE_PREFETCH
                            _mm_prefetch((const char *)(&cp_occ[(newSmem.k) >> CP_SHIFT]), _MM_HINT_T0);
                            _mm_prefetch((const char *)(&cp_occ[(newSmem.k + newSmem.s) >> CP_SHIFT]), _MM_HINT_T0);
#endif
                        }
                    }

                    bstate[b].bwd_numPrev = numCurr;

                    if(numCurr == 0)
                    {
                        bstate[b].bwd_done = 1;
                        numBwdActive--;
                    }
                    else
                    {
                        bstate[b].bwd_j--;
                        if(bstate[b].bwd_j < 0)
                        {
                            if((bstate[b].prevArray[0].n - bstate[b].prevArray[0].m + 1) >= minSeedLen)
                                matchArray[numTotalSmem++] = bstate[b].prevArray[0];
                            bstate[b].bwd_done = 1;
                            numBwdActive--;
                        }
                    }
                }
            }

            // Collect results
            for(uint32_t b = 0; b < batchSize; b++)
            {
                if(!bstate[b].eligible)
                {
                    query_pos_array[bstate[b].matchIdx] = bstate[b].next_x;
                    continue;
                }
                query_pos_array[bstate[b].matchIdx] = bstate[b].next_x;
            }
        }
    }

    _mm_free(batchPrevMem);
    (*__numTotalSmem) = numTotalSmem;
}

void FMI_search::getSMEMsAllPosOneThread(uint8_t *enc_qdb,
                                         int32_t *min_intv_array,
                                         int32_t *rid_array,
                                         int32_t numReads,
                                         int32_t batch_size,
                                         const bseq1_t *seq_,
                                         int32_t *query_cum_len_ar,
                                         int32_t max_readlength,
                                         int32_t minSeedLen,
                                         SMEM *matchArray,
                                         int64_t *__numTotalSmem)
{
    int16_t *query_pos_array = (int16_t *)_mm_malloc(numReads * sizeof(int16_t), 64);
    
    int32_t i;
    for(i = 0; i < numReads; i++)
        query_pos_array[i] = 0;

    int32_t numActive = numReads;
    (*__numTotalSmem) = 0;

    do
    {
        int32_t head = 0;
        int32_t tail = 0;
        for(head = 0; head < numActive; head++)
        {
            int readlength = seq_[rid_array[head]].l_seq;
            if(query_pos_array[head] < readlength)
            {
                rid_array[tail] = rid_array[head];
                query_pos_array[tail] = query_pos_array[head];
                min_intv_array[tail] = min_intv_array[head];
                tail++;             
            }               
        }
        getSMEMsOnePosOneThread(enc_qdb,
                                query_pos_array,
                                min_intv_array,
                                rid_array,
                                tail,
                                batch_size,
                                seq_,
                                query_cum_len_ar,
                                max_readlength,
                                minSeedLen,
                                matchArray,
                                __numTotalSmem);
        numActive = tail;
    } while(numActive > 0);

    _mm_free(query_pos_array);
}

int64_t FMI_search::bwtSeedStrategyAllPosOneThread(uint8_t *enc_qdb,
                                                   int32_t *max_intv_array,
                                                   int32_t numReads,
                                                   const bseq1_t *seq_,
                                                   int32_t *query_cum_len_ar,
                                                   int32_t minSeedLen,
                                                   SMEM *matchArray)
{
    int32_t i;

    int64_t numTotalSeed = 0;

#define SEED_BATCH_SIZE 8
    struct SeedState {
        int32_t rid;
        int16_t x, j, readlength;
        int32_t offset;
        SMEM smem;
        int next_x;
        bool active;
        bool found;
    };

    for(i = 0; i < numReads; i += SEED_BATCH_SIZE)
    {
        int32_t batch = (i + SEED_BATCH_SIZE <= numReads) ? SEED_BATCH_SIZE : (numReads - i);
        SeedState states[SEED_BATCH_SIZE];

        // Phase A: Initialize batch — find the first valid seed start for each read
        int numActive = 0;
        for(int b = 0; b < batch; b++)
        {
            int32_t rid = i + b;
            int readlength = seq_[rid].l_seq;
            states[b].rid = rid;
            states[b].readlength = readlength;
            states[b].offset = query_cum_len_ar[rid];
            states[b].x = 0;
            states[b].active = false;
            states[b].found = false;

            // Find first valid position
            while(states[b].x < readlength)
            {
                uint8_t a = enc_qdb[states[b].offset + states[b].x];
                if(a < 4)
                {
                    states[b].smem.rid = rid;
                    states[b].smem.m = states[b].x;
                    states[b].smem.n = states[b].x;
                    states[b].smem.k = count[a];
                    states[b].smem.l = count[3 - a];
                    states[b].smem.s = count[a+1] - count[a];
                    states[b].j = states[b].x + 1;
                    states[b].next_x = states[b].x + 1;
                    states[b].active = true;
                    states[b].found = false;
                    numActive++;
                    break;
                }
                states[b].x++;
            }
        }

        // Phase B: Interleaved forward extension across reads
        while(numActive > 0)
        {
            // Pass A: Batch prefetch cp_occ for all active reads
#ifdef __aarch64__
            for(int b = 0; b < batch; b++)
            {
                if(!states[b].active) continue;
                __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(&cp_occ[states[b].smem.l >> CP_SHIFT]));
                __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(&cp_occ[states[b].smem.k >> CP_SHIFT]));
            }
#else
            for(int b = 0; b < batch; b++)
            {
                if(!states[b].active) continue;
                _mm_prefetch((const char *)(&cp_occ[(states[b].smem.k) >> CP_SHIFT]), _MM_HINT_T0);
                _mm_prefetch((const char *)(&cp_occ[(states[b].smem.l) >> CP_SHIFT]), _MM_HINT_T0);
            }
#endif

            // Pass B: Compute one forward extension step per active read
            for(int b = 0; b < batch; b++)
            {
                if(!states[b].active) continue;

                if(states[b].j >= states[b].readlength)
                {
                    // Reached end of read — this seed is done, move to next start position
                    states[b].x = states[b].next_x;
                    states[b].active = false;
                    numActive--;

                    // Find next valid seed start
                    while(states[b].x < states[b].readlength)
                    {
                        uint8_t a = enc_qdb[states[b].offset + states[b].x];
                        if(a < 4)
                        {
                            states[b].smem.rid = states[b].rid;
                            states[b].smem.m = states[b].x;
                            states[b].smem.n = states[b].x;
                            states[b].smem.k = count[a];
                            states[b].smem.l = count[3 - a];
                            states[b].smem.s = count[a+1] - count[a];
                            states[b].j = states[b].x + 1;
                            states[b].next_x = states[b].x + 1;
                            states[b].active = true;
                            states[b].found = false;
                            numActive++;
                            break;
                        }
                        states[b].x++;
                    }
                    continue;
                }

                uint8_t a = enc_qdb[states[b].offset + states[b].j];
                states[b].next_x = states[b].j + 1;

                if(a < 4)
                {
                    SMEM smem_ = states[b].smem;
                    smem_.k = states[b].smem.l;
                    smem_.l = states[b].smem.k;
                    SMEM newSmem_ = backwardExt(smem_, 3 - a);
                    SMEM newSmem = newSmem_;
                    newSmem.k = newSmem_.l;
                    newSmem.l = newSmem_.k;
                    newSmem.n = states[b].j;
                    states[b].smem = newSmem;

                    if((states[b].smem.s < max_intv_array[states[b].rid]) &&
                       ((states[b].smem.n - states[b].smem.m + 1) >= minSeedLen))
                    {
                        if(states[b].smem.s > 0)
                        {
                            matchArray[numTotalSeed++] = states[b].smem;
                        }
                        // Seed found — move to next start position
                        states[b].x = states[b].next_x;
                        states[b].active = false;
                        numActive--;

                        // Find next valid seed start
                        while(states[b].x < states[b].readlength)
                        {
                            uint8_t a2 = enc_qdb[states[b].offset + states[b].x];
                            if(a2 < 4)
                            {
                                states[b].smem.rid = states[b].rid;
                                states[b].smem.m = states[b].x;
                                states[b].smem.n = states[b].x;
                                states[b].smem.k = count[a2];
                                states[b].smem.l = count[3 - a2];
                                states[b].smem.s = count[a2+1] - count[a2];
                                states[b].j = states[b].x + 1;
                                states[b].next_x = states[b].x + 1;
                                states[b].active = true;
                                states[b].found = false;
                                numActive++;
                                break;
                            }
                            states[b].x++;
                        }
                    }
                    else
                    {
                        states[b].j++;
                    }
                }
                else
                {
                    // Hit N character — seed ends here, move to next position
                    states[b].x = states[b].next_x;
                    states[b].active = false;
                    numActive--;

                    while(states[b].x < states[b].readlength)
                    {
                        uint8_t a2 = enc_qdb[states[b].offset + states[b].x];
                        if(a2 < 4)
                        {
                            states[b].smem.rid = states[b].rid;
                            states[b].smem.m = states[b].x;
                            states[b].smem.n = states[b].x;
                            states[b].smem.k = count[a2];
                            states[b].smem.l = count[3 - a2];
                            states[b].smem.s = count[a2+1] - count[a2];
                            states[b].j = states[b].x + 1;
                            states[b].next_x = states[b].x + 1;
                            states[b].active = true;
                            states[b].found = false;
                            numActive++;
                            break;
                        }
                        states[b].x++;
                    }
                }
            }
        }
    }
#undef SEED_BATCH_SIZE
    return numTotalSeed;
}


void FMI_search::getSMEMs(uint8_t *enc_qdb,
        int32_t numReads,
        int32_t batch_size,
        int32_t readlength,
        int32_t minSeedLen,
        int32_t nthreads,
        SMEM *matchArray,
        int64_t *numTotalSmem)
{
    SMEM *prevArray = (SMEM *)_mm_malloc(nthreads * readlength * sizeof(SMEM), 64);
    SMEM *currArray = (SMEM *)_mm_malloc(nthreads * readlength * sizeof(SMEM), 64);


// #pragma omp parallel num_threads(nthreads)
    {
        int tid = 0; //omp_get_thread_num();   // removed omp
        numTotalSmem[tid] = 0;
        SMEM *myPrevArray = prevArray + tid * readlength;
        SMEM *myCurrArray = prevArray + tid * readlength;

        int32_t perThreadQuota = (numReads + (nthreads - 1)) / nthreads;
        int32_t first = tid * perThreadQuota;
        int32_t last  = (tid + 1) * perThreadQuota;
        if(last > numReads) last = numReads;
        SMEM *myMatchArray = matchArray + first * readlength;

        uint32_t i;
        // Perform SMEM for original reads
        for(i = first; i < last; i++)
        {
            int x = readlength - 1;
            int numPrev = 0;
            int numSmem = 0;

            while (x >= 0)
            {
                // Forward search
                SMEM smem;
                smem.rid = i;
                smem.m = x;
                smem.n = x;
                uint8_t a = enc_qdb[i * readlength + x];

                if(a > 3)
                {
                    x--;
                    continue;
                }
                smem.k = count[a];
                smem.l = count[3 - a];
                smem.s = count[a+1] - count[a];

                int j;
                for(j = x + 1; j < readlength; j++)
                {
                    a = enc_qdb[i * readlength + j];
                    if(a < 4)
                    {
                        SMEM smem_ = smem;

                        // Forward extension is backward extension with the BWT of reverse complement
                        smem_.k = smem.l;
                        smem_.l = smem.k;
                        SMEM newSmem_ = backwardExt_single(smem_, 3 - a);
                        SMEM newSmem = newSmem_;
                        newSmem.k = newSmem_.l;
                        newSmem.l = newSmem_.k;
                        newSmem.n = j;

                        if(newSmem.s != smem.s)
                        {
                            myPrevArray[numPrev] = smem;
                            numPrev++;
                        }
                        smem = newSmem;
                        if(newSmem.s == 0)
                        {
                            break;
                        }
                    }
                    else
                    {
                        myPrevArray[numPrev] = smem;
                        numPrev++;
                        break;
                    }
                }
                if(smem.s != 0)
                {
                    myPrevArray[numPrev++] = smem;
                }

                SMEM *curr, *prev;
                prev = myPrevArray;
                curr = myCurrArray;

                int p;
                for(p = 0; p < (numPrev/2); p++)
                {
                    SMEM temp = prev[p];
                    prev[p] = prev[numPrev - p - 1];
                    prev[numPrev - p - 1] = temp;
                }

                int next_x = x - 1;

                // Backward search
                int cur_j = readlength;
                for(j = x - 1; j >= 0; j--)
                {
                    int numCurr = 0;
                    int curr_s = -1;
                    a = enc_qdb[i * readlength + j];
                    //printf("a = %d\n", a);
                    if(a > 3)
                    {
                        next_x = j - 1;
                        break;
                    }
                    for(p = 0; p < numPrev; p++)
                    {
                        SMEM smem = prev[p];
                        SMEM newSmem = backwardExt_single(smem, a);
                        newSmem.m = j;

                        if(newSmem.s == 0)
                        {
                            if((numCurr == 0) && (j < cur_j))
                            {
                                cur_j = j;
                                if((smem.n - smem.m + 1) >= minSeedLen)
                                    myMatchArray[numTotalSmem[tid] + numSmem++] = smem;
                            }
                        }
                        if((newSmem.s != 0) && (newSmem.s != curr_s))
                        {
                            curr_s = newSmem.s;
                            curr[numCurr++] = newSmem;
                        }
                    }
                    SMEM *temp = prev;
                    prev = curr;
                    curr = temp;
                    numPrev = numCurr;
                    if(numCurr == 0)
                    {
                        next_x = j;
                        break;
                    }
                    else
                    {
                        next_x = j - 1;
                    }
                }
                if(numPrev != 0)
                {
                    SMEM smem = prev[0];
                    if((smem.n - smem.m + 1) >= minSeedLen)
                        myMatchArray[numTotalSmem[tid] + numSmem++] = smem;
                    numPrev = 0;
                }
                x = next_x;
            }
            numTotalSmem[tid] += numSmem;
        }
    }

    _mm_free(prevArray);
    _mm_free(currArray);
}


int compare_smem(const void *a, const void *b)
{
    SMEM *pa = (SMEM *)a;
    SMEM *pb = (SMEM *)b;

    if(pa->rid < pb->rid)
        return -1;
    if(pa->rid > pb->rid)
        return 1;

    if(pa->m < pb->m)
        return -1;
    if(pa->m > pb->m)
        return 1;
    if(pa->n > pb->n)
        return -1;
    if(pa->n < pb->n)
        return 1;
    return 0;
}

void FMI_search::sortSMEMs(SMEM *matchArray,
        int64_t numTotalSmem[],
        int32_t numReads,
        int32_t readlength,
        int nthreads)
{
    int tid;
    int32_t perThreadQuota = (numReads + (nthreads - 1)) / nthreads;
    for(tid = 0; tid < nthreads; tid++)
    {
        int32_t first = tid * perThreadQuota;
        SMEM *myMatchArray = matchArray + first * readlength;
        qsort(myMatchArray, numTotalSmem[tid], sizeof(SMEM), compare_smem);
    }
}


SMEM FMI_search::backwardExt(SMEM smem, uint8_t a)
{
    //beCalls++;
    uint8_t b;

    int64_t k[4], l[4], s[4];
    for(b = 0; b < 4; b++)
    {
        int64_t sp = (int64_t)(smem.k);
        int64_t ep = (int64_t)(smem.k) + (int64_t)(smem.s);
        GET_OCC(sp, b, occ_id_sp, y_sp, occ_sp, one_hot_bwt_str_c_sp, match_mask_sp);
        GET_OCC(ep, b, occ_id_ep, y_ep, occ_ep, one_hot_bwt_str_c_ep, match_mask_ep);
        k[b] = count[b] + occ_sp;
        s[b] = occ_ep - occ_sp;
    }

    int64_t sentinel_offset = 0;
    if((smem.k <= sentinel_index) && ((smem.k + smem.s) > sentinel_index)) sentinel_offset = 1;
    l[3] = smem.l + sentinel_offset;
    l[2] = l[3] + s[3];
    l[1] = l[2] + s[2];
    l[0] = l[1] + s[1];

    smem.k = k[a];
    smem.l = l[a];
    smem.s = s[a];
    return smem;
}


// 单碱基后向扩展：只计算碱基a及序号>a的occ，减少cp_occ随机访问次数
// 原始backwardExt: 8次occ访问（4碱基×2端点）
// backwardExt_single: a=3→2次, a=2→4次, a=1→6次, a=0→8次, 平均5次（省37.5%）
#ifdef KUNPENG_ARM64
/*
 * 一次装入同一 checkpoint 的 4 个 one_hot 字（32 字节，在 cp_occ[id] 内连续），
 * 用 vcntq_u8 + 三级 vpaddlq 一次得到 4 个 64 位 lane 的 popcount。
 * 归约后：第一个寄存器的两个 lane 对应碱基 0/1，第二个对应 2/3。
 * 注意不能把相邻 lane 再相加——那样会把两个碱基的计数混在一起。
 */
static inline void occ4_popcount_neon(const uint64_t *one_hot, uint64_t mask, uint64_t out[4])
{
    uint64x2_t m   = vdupq_n_u64(mask);
    uint64x2_t v01 = vld1q_u64(one_hot);
    uint64x2_t v23 = vld1q_u64(one_hot + 2);
    uint8x16_t c01 = vcntq_u8(vreinterpretq_u8_u64(vandq_u64(v01, m)));
    uint8x16_t c23 = vcntq_u8(vreinterpretq_u8_u64(vandq_u64(v23, m)));
    uint64x2_t r01 = vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(c01)));
    uint64x2_t r23 = vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(c23)));
    out[0] = vgetq_lane_u64(r01, 0);
    out[1] = vgetq_lane_u64(r01, 1);
    out[2] = vgetq_lane_u64(r23, 0);
    out[3] = vgetq_lane_u64(r23, 1);
}
#endif

SMEM FMI_search::backwardExt_single(SMEM smem, uint8_t a)
{
    int64_t sp = (int64_t)(smem.k);
    int64_t ep = (int64_t)(smem.k) + (int64_t)(smem.s);
#ifdef KUNPENG_ARM64
    /*
     * NEON 路径：原实现对每个 b>a 都重新读一次 cp_occ[sp]/cp_occ[ep] 并做一次标量
     * popcount（a=0 时共 8 次、同一个结构体被反复取指）。这里每个端点只读一次
     * 结构体、一次算出 4 路 popcount，再按 b>a 累加出 l_a，结果与标量版逐位相同。
     */
    int64_t occ_sp4[4], occ_ep4[4];
    {
        const CP_OCC *o = &cp_occ[sp >> CP_SHIFT];
        uint64_t pop[4];
        occ4_popcount_neon(o->one_hot_bwt_str, one_hot_mask_array[sp & CP_MASK], pop);
        for (int b = 0; b < 4; ++b) occ_sp4[b] = o->cp_count[b] + (int64_t)pop[b];
    }
    {
        const CP_OCC *o = &cp_occ[ep >> CP_SHIFT];
        uint64_t pop[4];
        occ4_popcount_neon(o->one_hot_bwt_str, one_hot_mask_array[ep & CP_MASK], pop);
        for (int b = 0; b < 4; ++b) occ_ep4[b] = o->cp_count[b] + (int64_t)pop[b];
    }

    int64_t k_a = count[a] + occ_sp4[a];
    int64_t s_a = occ_ep4[a] - occ_sp4[a];

    int64_t sentinel_offset = 0;
    if ((smem.k <= sentinel_index) && ((smem.k + smem.s) > sentinel_index)) sentinel_offset = 1;

    int64_t l_a = smem.l + sentinel_offset;
    for (int b = 3; b > (int)a; --b) l_a += occ_ep4[b] - occ_sp4[b];

    smem.k = k_a;
    smem.l = l_a;
    smem.s = s_a;
    return smem;
#else

    // 计算目标碱基a的k和s
    int64_t occ_sp_a, occ_ep_a;
    {
        int64_t occ_id = sp >> CP_SHIFT;
        int64_t y = sp & CP_MASK;
        occ_sp_a = cp_occ[occ_id].cp_count[a];
        uint64_t one_hot = cp_occ[occ_id].one_hot_bwt_str[a];
        uint64_t mask = one_hot & one_hot_mask_array[y];
        occ_sp_a += popcount64(mask);
    }
    {
        int64_t occ_id = ep >> CP_SHIFT;
        int64_t y = ep & CP_MASK;
        occ_ep_a = cp_occ[occ_id].cp_count[a];
        uint64_t one_hot = cp_occ[occ_id].one_hot_bwt_str[a];
        uint64_t mask = one_hot & one_hot_mask_array[y];
        occ_ep_a += popcount64(mask);
    }
    int64_t k_a = count[a] + occ_sp_a;
    int64_t s_a = occ_ep_a - occ_sp_a;

    // 计算l[a] = smem.l + sentinel_offset + sum(s[b], b > a)
    int64_t sentinel_offset = 0;
    if((smem.k <= sentinel_index) && ((smem.k + smem.s) > sentinel_index)) sentinel_offset = 1;

    int64_t l_a;
    switch(a)
    {
        case 3:
            l_a = smem.l + sentinel_offset;
            break;
        case 2:
        {
            int64_t s3;
            {
                int64_t occ_sp_b, occ_ep_b;
                {
                    int64_t occ_id = sp >> CP_SHIFT;
                    int64_t y = sp & CP_MASK;
                    occ_sp_b = cp_occ[occ_id].cp_count[3];
                    uint64_t one_hot = cp_occ[occ_id].one_hot_bwt_str[3];
                    uint64_t mask = one_hot & one_hot_mask_array[y];
                    occ_sp_b += popcount64(mask);
                }
                {
                    int64_t occ_id = ep >> CP_SHIFT;
                    int64_t y = ep & CP_MASK;
                    occ_ep_b = cp_occ[occ_id].cp_count[3];
                    uint64_t one_hot = cp_occ[occ_id].one_hot_bwt_str[3];
                    uint64_t mask = one_hot & one_hot_mask_array[y];
                    occ_ep_b += popcount64(mask);
                }
                s3 = occ_ep_b - occ_sp_b;
            }
            l_a = smem.l + sentinel_offset + s3;
            break;
        }
        case 1:
        {
            int64_t s3, s2;
            {
                int64_t occ_sp_b, occ_ep_b;
                {
                    int64_t occ_id = sp >> CP_SHIFT;
                    int64_t y = sp & CP_MASK;
                    occ_sp_b = cp_occ[occ_id].cp_count[3];
                    uint64_t one_hot = cp_occ[occ_id].one_hot_bwt_str[3];
                    uint64_t mask = one_hot & one_hot_mask_array[y];
                    occ_sp_b += popcount64(mask);
                }
                {
                    int64_t occ_id = ep >> CP_SHIFT;
                    int64_t y = ep & CP_MASK;
                    occ_ep_b = cp_occ[occ_id].cp_count[3];
                    uint64_t one_hot = cp_occ[occ_id].one_hot_bwt_str[3];
                    uint64_t mask = one_hot & one_hot_mask_array[y];
                    occ_ep_b += popcount64(mask);
                }
                s3 = occ_ep_b - occ_sp_b;
            }
            {
                int64_t occ_sp_b, occ_ep_b;
                {
                    int64_t occ_id = sp >> CP_SHIFT;
                    int64_t y = sp & CP_MASK;
                    occ_sp_b = cp_occ[occ_id].cp_count[2];
                    uint64_t one_hot = cp_occ[occ_id].one_hot_bwt_str[2];
                    uint64_t mask = one_hot & one_hot_mask_array[y];
                    occ_sp_b += popcount64(mask);
                }
                {
                    int64_t occ_id = ep >> CP_SHIFT;
                    int64_t y = ep & CP_MASK;
                    occ_ep_b = cp_occ[occ_id].cp_count[2];
                    uint64_t one_hot = cp_occ[occ_id].one_hot_bwt_str[2];
                    uint64_t mask = one_hot & one_hot_mask_array[y];
                    occ_ep_b += popcount64(mask);
                }
                s2 = occ_ep_b - occ_sp_b;
            }
            l_a = smem.l + sentinel_offset + s3 + s2;
            break;
        }
        case 0:
        default:
        {
            int64_t s3, s2, s1;
            {
                int64_t occ_sp_b, occ_ep_b;
                {
                    int64_t occ_id = sp >> CP_SHIFT;
                    int64_t y = sp & CP_MASK;
                    occ_sp_b = cp_occ[occ_id].cp_count[3];
                    uint64_t one_hot = cp_occ[occ_id].one_hot_bwt_str[3];
                    uint64_t mask = one_hot & one_hot_mask_array[y];
                    occ_sp_b += popcount64(mask);
                }
                {
                    int64_t occ_id = ep >> CP_SHIFT;
                    int64_t y = ep & CP_MASK;
                    occ_ep_b = cp_occ[occ_id].cp_count[3];
                    uint64_t one_hot = cp_occ[occ_id].one_hot_bwt_str[3];
                    uint64_t mask = one_hot & one_hot_mask_array[y];
                    occ_ep_b += popcount64(mask);
                }
                s3 = occ_ep_b - occ_sp_b;
            }
            {
                int64_t occ_sp_b, occ_ep_b;
                {
                    int64_t occ_id = sp >> CP_SHIFT;
                    int64_t y = sp & CP_MASK;
                    occ_sp_b = cp_occ[occ_id].cp_count[2];
                    uint64_t one_hot = cp_occ[occ_id].one_hot_bwt_str[2];
                    uint64_t mask = one_hot & one_hot_mask_array[y];
                    occ_sp_b += popcount64(mask);
                }
                {
                    int64_t occ_id = ep >> CP_SHIFT;
                    int64_t y = ep & CP_MASK;
                    occ_ep_b = cp_occ[occ_id].cp_count[2];
                    uint64_t one_hot = cp_occ[occ_id].one_hot_bwt_str[2];
                    uint64_t mask = one_hot & one_hot_mask_array[y];
                    occ_ep_b += popcount64(mask);
                }
                s2 = occ_ep_b - occ_sp_b;
            }
            {
                int64_t occ_sp_b, occ_ep_b;
                {
                    int64_t occ_id = sp >> CP_SHIFT;
                    int64_t y = sp & CP_MASK;
                    occ_sp_b = cp_occ[occ_id].cp_count[1];
                    uint64_t one_hot = cp_occ[occ_id].one_hot_bwt_str[1];
                    uint64_t mask = one_hot & one_hot_mask_array[y];
                    occ_sp_b += popcount64(mask);
                }
                {
                    int64_t occ_id = ep >> CP_SHIFT;
                    int64_t y = ep & CP_MASK;
                    occ_ep_b = cp_occ[occ_id].cp_count[1];
                    uint64_t one_hot = cp_occ[occ_id].one_hot_bwt_str[1];
                    uint64_t mask = one_hot & one_hot_mask_array[y];
                    occ_ep_b += popcount64(mask);
                }
                s1 = occ_ep_b - occ_sp_b;
            }
            l_a = smem.l + sentinel_offset + s3 + s2 + s1;
            break;
        }
    }

    smem.k = k_a;
    smem.l = l_a;
    smem.s = s_a;
    return smem;
#endif
}

int64_t FMI_search::get_sa_entry(int64_t pos)
{
    int64_t sa_entry = sa_ms_byte[pos];
    sa_entry = sa_entry << 32;
    sa_entry = sa_entry + sa_ls_word[pos];
    return sa_entry;
}

void FMI_search::get_sa_entries(int64_t *posArray, int64_t *coordArray, uint32_t count, int32_t nthreads)
{
    uint32_t i;
// #pragma omp parallel for num_threads(nthreads)
    for(i = 0; i < count; i++)
    {
        int64_t pos = posArray[i];
        int64_t sa_entry = sa_ms_byte[pos];
        sa_entry = sa_entry << 32;
        sa_entry = sa_entry + sa_ls_word[pos];
        //_mm_prefetch((const char *)(sa_ms_byte + pos + SAL_PFD), _MM_HINT_T0);
        coordArray[i] = sa_entry;
    }
}

void FMI_search::get_sa_entries(SMEM *smemArray, int64_t *coordArray, int32_t *coordCountArray, uint32_t count, int32_t max_occ)
{
    uint32_t i;
    int32_t totalCoordCount = 0;
    for(i = 0; i < count; i++)
    {
        int32_t c = 0;
        SMEM smem = smemArray[i];
        int64_t hi = smem.k + smem.s;
        int64_t step = (smem.s > max_occ) ? smem.s / max_occ : 1;
        int64_t j;
        for(j = smem.k; (j < hi) && (c < max_occ); j+=step, c++)
        {
            int64_t pos = j;
            int64_t sa_entry = sa_ms_byte[pos];
            sa_entry = sa_entry << 32;
            sa_entry = sa_entry + sa_ls_word[pos];
            //_mm_prefetch((const char *)(sa_ms_byte + pos + SAL_PFD * step), _MM_HINT_T0);
            coordArray[totalCoordCount + c] = sa_entry;
        }
        coordCountArray[i] = c;
        totalCoordCount += c;
    }
}

// sa_compression
int64_t FMI_search::get_sa_entry_compressed(int64_t pos, int tid)
{
    if ((pos & SA_COMPX_MASK) == 0) {
        
        #if  SA_COMPRESSION
        int64_t sa_entry = sa_ms_byte[pos >> SA_COMPX];
        #else
        int64_t sa_entry = sa_ms_byte[pos];     // simulation
        #endif
        
        sa_entry = sa_entry << 32;
        
        #if  SA_COMPRESSION
        sa_entry = sa_entry + sa_ls_word[pos >> SA_COMPX];
        #else
        sa_entry = sa_entry + sa_ls_word[pos];   // simulation
        #endif
        
        return sa_entry;        
    }
    else {
        // tprof[MEM_CHAIN][tid] ++;
        int64_t offset = 0; 
        int64_t sp = pos;
        while(true)
        {
            int64_t occ_id_pp_ = sp >> CP_SHIFT;
            int64_t y_pp_ = CP_BLOCK_SIZE - (sp & CP_MASK) - 1; 
            uint64_t *one_hot_bwt_str = cp_occ[occ_id_pp_].one_hot_bwt_str;
            uint8_t b;

            if((one_hot_bwt_str[0] >> y_pp_) & 1)
                b = 0;
            else if((one_hot_bwt_str[1] >> y_pp_) & 1)
                b = 1;
            else if((one_hot_bwt_str[2] >> y_pp_) & 1)
                b = 2;
            else if((one_hot_bwt_str[3] >> y_pp_) & 1)
                b = 3;
            else
                b = 4;

            if (b == 4) {
                return offset;
            }

            GET_OCC(sp, b, occ_id_sp, y_sp, occ_sp, one_hot_bwt_str_c_sp, match_mask_sp);

            sp = count[b] + occ_sp;
            
            offset ++;
            // tprof[ALIGN1][tid] ++;
            if ((sp & SA_COMPX_MASK) == 0) break;
        }
        // assert((reference_seq_len >> SA_COMPX) - 1 >= (sp >> SA_COMPX));
        #if  SA_COMPRESSION
        int64_t sa_entry = sa_ms_byte[sp >> SA_COMPX];
        #else
        int64_t sa_entry = sa_ms_byte[sp];      // simultion
        #endif
        
        sa_entry = sa_entry << 32;

        #if  SA_COMPRESSION
        sa_entry = sa_entry + sa_ls_word[sp >> SA_COMPX];
        #else
        sa_entry = sa_entry + sa_ls_word[sp];      // simulation
        #endif
        
        sa_entry += offset;
        return sa_entry;
    }
}

void FMI_search::get_sa_entries(SMEM *smemArray, int64_t *coordArray, int32_t *coordCountArray, uint32_t count, int32_t max_occ, int tid)
{
    
    uint32_t i;
    int32_t totalCoordCount = 0;
    for(i = 0; i < count; i++)
    {
        int32_t c = 0;
        SMEM smem = smemArray[i];
        int64_t hi = smem.k + smem.s;
        int64_t step = (smem.s > max_occ) ? smem.s / max_occ : 1;
        int64_t j;
        for(j = smem.k; (j < hi) && (c < max_occ); j+=step, c++)
        {
            int64_t pos = j;
            int64_t sa_entry = get_sa_entry_compressed(pos, tid);
            coordArray[totalCoordCount + c] = sa_entry;
        }
        // coordCountArray[i] = c;
        *coordCountArray += c;
        totalCoordCount += c;
    }
}

// SA_COPMRESSION w/ PREFETCH
int64_t FMI_search::call_one_step(int64_t pos, int64_t &sa_entry, int64_t &offset)
{
    if ((pos & SA_COMPX_MASK) == 0) {        
        sa_entry = sa_ms_byte[pos >> SA_COMPX];        
        sa_entry = sa_entry << 32;        
        sa_entry = sa_entry + sa_ls_word[pos >> SA_COMPX];        
        // return sa_entry;
        return 1;
    }
    else {
        // int64_t offset = 0; 
        int64_t sp = pos;

        int64_t occ_id_pp_ = sp >> CP_SHIFT;
        int64_t y_pp_ = CP_BLOCK_SIZE - (sp & CP_MASK) - 1; 
        uint64_t *one_hot_bwt_str = cp_occ[occ_id_pp_].one_hot_bwt_str;
        uint8_t b;

        if((one_hot_bwt_str[0] >> y_pp_) & 1)
            b = 0;
        else if((one_hot_bwt_str[1] >> y_pp_) & 1)
            b = 1;
        else if((one_hot_bwt_str[2] >> y_pp_) & 1)
            b = 2;
        else if((one_hot_bwt_str[3] >> y_pp_) & 1)
            b = 3;
        else
            b = 4;
        if (b == 4) {
            sa_entry = 0;
            return 1;
        }
        
        GET_OCC(sp, b, occ_id_sp, y_sp, occ_sp, one_hot_bwt_str_c_sp, match_mask_sp);
        
        sp = count[b] + occ_sp;
        
        offset ++;
        if ((sp & SA_COMPX_MASK) == 0) {
    
            sa_entry = sa_ms_byte[sp >> SA_COMPX];        
            sa_entry = sa_entry << 32;
            sa_entry = sa_entry + sa_ls_word[sp >> SA_COMPX];
            
            sa_entry += offset;
            // return sa_entry;
            return 1;
        }
        else {
            sa_entry = sp;
            return 0;
        }
    } // else
}

void FMI_search::get_sa_entries_prefetch(SMEM *smemArray, int64_t *coordArray,
                                         int64_t *coordCountArray, int64_t count,
                                         const int32_t max_occ, int tid, int64_t &id_)
{
    
    // uint32_t i;
    int32_t totalCoordCount = 0;
    int32_t mem_lim = 0, id = 0;
    
    for(int i = 0; i < count; i++)
    {
        int32_t c = 0;
        SMEM smem = smemArray[i];
        mem_lim += smem.s;
    }

    int64_t *pos_ar = (int64_t *) _mm_malloc( mem_lim * sizeof(int64_t), 64);
    int64_t *map_ar = (int64_t *) _mm_malloc( mem_lim * sizeof(int64_t), 64);

    for(int i = 0; i < count; i++)
    {
        int32_t c = 0;
        SMEM smem = smemArray[i];
        int64_t hi = smem.k + smem.s;
        int64_t step = (smem.s > max_occ) ? smem.s / max_occ : 1;
        int64_t j;
        for(j = smem.k; (j < hi) && (c < max_occ); j+=step, c++)
        {
            int64_t pos = j;
             pos_ar[id]  = pos;
             map_ar[id++] = totalCoordCount + c;
            // int64_t sa_entry = get_sa_entry_compressed(pos, tid);
            // coordArray[totalCoordCount + c] = sa_entry;
        }
        //coordCountArray[i] = c;
        *coordCountArray += c;
        totalCoordCount += c;
    }
    
    id_ += id;
    
    const int32_t sa_batch_size = 20;
    int64_t working_set[sa_batch_size], map_pos[sa_batch_size];;
    int64_t offset[sa_batch_size] = {-1};
    
    int i = 0, j = 0;    
    while(i<id && j<sa_batch_size)
    {
        int64_t pos =  pos_ar[i];
        working_set[j] = pos;
        map_pos[j] = map_ar[i];
        offset[j] = 0;
        
        if (pos & SA_COMPX_MASK == 0) {
            _mm_prefetch(&sa_ms_byte[pos >> SA_COMPX], _MM_HINT_T0);
            _mm_prefetch(&sa_ls_word[pos >> SA_COMPX], _MM_HINT_T0);
        }
        else {
            int64_t occ_id_pp_ = pos >> CP_SHIFT;
            _mm_prefetch(&cp_occ[occ_id_pp_], _MM_HINT_T0);
        }
        i++;
        j++;
    }
        
    int lim = j, all_quit = 0;
    while (all_quit < id)
    {
        
        for (int k=0; k<lim; k++)
        {
            int64_t sp = 0, pos = 0;
            bool quit;
            if (offset[k] >= 0) {
                quit = call_one_step(working_set[k], sp, offset[k]);
            }
            else
                continue;
            
            if (quit) {
                coordArray[map_pos[k]] = sp;
                all_quit ++;
                
                if (i < id)
                {
                    pos = pos_ar[i];
                    working_set[k] = pos;
                    map_pos[k] = map_ar[i++];
                    offset[k] = 0;
                    
                    if (pos & SA_COMPX_MASK == 0) {
                        _mm_prefetch(&sa_ms_byte[pos >> SA_COMPX], _MM_HINT_T0);
                        _mm_prefetch(&sa_ls_word[pos >> SA_COMPX], _MM_HINT_T0);
                    }
                    else {
                        int64_t occ_id_pp_ = pos >> CP_SHIFT;
                        _mm_prefetch(&cp_occ[occ_id_pp_], _MM_HINT_T0);
                    }
                }
                else
                    offset[k] = -1;
            }
            else {
                working_set[k] = sp;
                if (sp & SA_COMPX_MASK == 0) {
                    _mm_prefetch(&sa_ms_byte[sp >> SA_COMPX], _MM_HINT_T0);
                    _mm_prefetch(&sa_ls_word[sp >> SA_COMPX], _MM_HINT_T0);
                }
                else {
                    int64_t occ_id_pp_ = sp >> CP_SHIFT;
                    _mm_prefetch(&cp_occ[occ_id_pp_], _MM_HINT_T0);
                }                
            }
        }
    }
    
    _mm_free(pos_ar);
    _mm_free(map_ar);
}
